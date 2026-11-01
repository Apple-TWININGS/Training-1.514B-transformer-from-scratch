# -*- coding: utf-8 -*-
"""分块并行上传（本地 → 云端），用于家宽上行单流只有 ~50 KB/s 的场景。

为什么不用 `_parallel_put.py`：那个脚本硬编码远端目录、默认 4 连接；
实测这条链路**单流 ~50 KB/s，但多流线性叠加**（6 流 320 KB/s、16 流 640 KB/s）。
所以切成小块 + 多条独立 scp 连接，远端 cat 拼回。

用法：
    python _chunk_put.py gpu.env.b1b <本地文件...> --remote-dir /root/autodl-tmp/x --chunk-mb 100 --conn 24

校验（不猜）：
  ① 远端 cat 出来的字节数 == 本地文件大小
  ② 远端 md5sum == 本地 md5（边切边算）
  ③ 失败重试 3 次；任一块 3 次失败 → 整体报错退出，不拼
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import pathlib
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

KEY = os.path.expanduser(r"~\.ssh\id_ed25519_gpu")
SCP = r"C:\WINDOWS\System32\OpenSSH\scp.exe"
SSH = r"C:\WINDOWS\System32\OpenSSH\ssh.exe"

_print_lock = threading.Lock()


def say(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_env(path: pathlib.Path):
    host = port = user = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if k == "GPU_HOST":
            host = v
        elif k == "GPU_PORT":
            port = v
        elif k == "GPU_USER":
            user = v
    return host, port, user


def ssh(host, port, cmd, timeout=3600):
    r = subprocess.run([SSH, "-p", str(port), "-i", KEY, "-o", "BatchMode=yes",
                        "-o", "StrictHostKeyChecking=no", f"root@{host}", cmd],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("env")
    ap.add_argument("srcs", nargs="+")
    ap.add_argument("--remote-dir", default="/root/autodl-tmp/_incoming")
    ap.add_argument("--chunk-mb", type=int, default=100)
    ap.add_argument("--conn", type=int, default=24)
    ap.add_argument("--retries", type=int, default=3)
    a = ap.parse_args()

    host, port, _ = read_env(pathlib.Path(a.env) if pathlib.Path(a.env).is_absolute()
                             else pathlib.Path(r"D:\my_projects\_dsh_gpu") / a.env)
    rc, out = ssh(host, port, f"mkdir -p {a.remote_dir}")
    if rc != 0:
        print("远端建目录失败", out)
        return 2

    for src in a.srcs:
        p = pathlib.Path(src)
        if not p.is_file():
            print(f"没有 {src}")
            return 2
        size = p.stat().st_size
        n = max(1, math.ceil(size / (a.chunk_mb * 1024 * 1024)))
        rdir = f"{a.remote_dir}/{p.name}.parts"
        ssh(host, port, f"rm -rf {rdir} && mkdir -p {rdir}")
        say(f"{p.name}: {size/2**30:.2f} GiB · {n} 块 × ~{a.chunk_mb} MB · 并发 {a.conn}")

        # 切块（本地临时目录），同时算 md5
        tmp = pathlib.Path(os.environ["TEMP"]) / f"_cp_{p.name}"
        tmp.mkdir(exist_ok=True)
        h = hashlib.md5()
        parts = []
        with open(p, "rb") as f:
            for i in range(n):
                data = f.read(a.chunk_mb * 1024 * 1024)
                if not data:
                    break
                h.update(data)
                q = tmp / f"{p.name}.part{i:03d}"
                q.write_bytes(data)
                parts.append(q)
        say(f"  切块完成 {len(parts)} · 本地 md5 {h.hexdigest()}")

        #: 断点续传：远端块大小 == 本地块大小 就跳过（实例重启后重跑不重传）
        rc, out = ssh(host, port, f"ls -l {rdir} 2>/dev/null")
        remote_sz = {}
        for ln in (out or '').splitlines():
            f2 = ln.split()
            if len(f2) >= 9 and f2[-1].startswith(p.name):
                try:
                    remote_sz[f2[-1]] = int(f2[4])
                except Exception:
                    pass
        skipped = 0

        t0 = time.time()
        done = [0]

        def one(q: pathlib.Path):
            nonlocal skipped
            if remote_sz.get(q.name) == q.stat().st_size:
                skipped += 1
                done[0] += 1
                return True
            for attempt in range(1, a.retries + 1):
                r = subprocess.run([SCP, "-P", str(port), "-i", KEY,
                                    "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                                    str(q), f"root@{host}:{rdir}/{q.name}"],
                                   capture_output=True, text=True, encoding="utf-8",
                                   errors="replace")
                if r.returncode == 0:
                    done[0] += 1
                    if done[0] % 5 == 0 or done[0] == len(parts):
                        el = time.time() - t0
                        sent = sum(x.stat().st_size for x in parts[:done[0]])
                        say(f"  {done[0]}/{len(parts)} · {sent/2**20:.0f} MB · "
                            f"{sent/2**20/max(el,1):.2f} MB/s")
                    return True
                time.sleep(2 * attempt)
            say(f"  ✗ {q.name} 重试 {a.retries} 次仍失败")
            return False

        say(f"  远端已有完整块 {len(remote_sz)}（其中可跳过 {skipped}）")
        with ThreadPoolExecutor(max_workers=a.conn) as ex:
            oks = list(ex.map(one, parts))
        if not all(oks):
            say("❌ 有块失败 → 不拼接")
            return 3
        el = time.time() - t0
        say(f"  全部到齐 {el:.0f}s · {size/2**20/max(el,1):.2f} MB/s")

        names = " ".join(q.name for q in parts)
        target = f"{a.remote_dir}/{p.name}"
        rc, out = ssh(host, port,
                      f"cd {rdir} && cat {names} > {target} && "
                      f"stat -c %s {target} && md5sum {target}", 3600)
        if rc != 0:
            say("❌ 拼接失败 " + out[-200:])
            return 3
        lines = [x for x in out.splitlines() if x.strip()]
        got_size = int(lines[-2].strip()) if len(lines) >= 2 else -1
        got_md5 = lines[-1].split()[0] if lines else ""
        if got_size != size:
            say(f"❌ 字节数不符 本地 {size} ≠ 远端 {got_size}")
            return 3
        if got_md5 != h.hexdigest():
            say(f"❌ md5 不符 本地 {h.hexdigest()} ≠ 远端 {got_md5}")
            return 3
        say(f"✅ {p.name} 字节+md5 全对 → {target}")
        ssh(host, port, f"rm -rf {rdir}")
        for q in parts:
            q.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
