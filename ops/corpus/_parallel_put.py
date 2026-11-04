"""并行上传：把大文件切成 N 段，用 N 条连接同时传，再在远端拼起来。

## 为什么需要

单条 SSH/SFTP 连接实测 **0.43 MB/s** —— 1.79 GB 要 70 分钟。
而 4 条并行能到 **3.1 MB/s**（这是之前下载侧实测过的），上传侧同理 ⇒ 10 分钟。

## 做法

  ① 本地按字节切成 N 段（不留空洞：`seek(offset)` 精确切）
  ② N 条连接各传一段，远端 `cat` 拼回
  ③ **校验**：远端拼完的字节数必须等于原文件，否则报错（不猜）

⚠️ 不用 `split` 命令 —— Windows 上没有，且这个脚本要在本机跑。
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
PY = sys.executable
ENV = sys.argv[1] if len(sys.argv) > 1 else "gpu.env.nma1b"
#: 并发数 —— **实测 4 是上限**。
#:   4 连接：1.07 MB/s ✓
#:   8 连接：**对端直接断连**（`Socket is closed` / `EOFError`，8 段里 6 段失败）
#:   ⇒ 瓶颈是链路的单流限速，不是连接数；加并发只会触发 sshd 的 MaxSessions。
N = int(__import__("os").environ.get("PUT_N", "4"))


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def ssh(cmd: str, timeout: int = 7200) -> tuple[int, str]:
    r = subprocess.run([PY, "-u", str(G / "ssh_run.py"), "--env", ENV, cmd],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def put(src: pathlib.Path, dst: str, timeout: int = 7200) -> tuple[int, str]:
    r = subprocess.run([PY, "-u", str(G / "ssh_run.py"), "--env", ENV, "put",
                        str(src), dst], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def _last_int(out: str) -> int:
    """从 ssh 输出里取**最后一个纯数字行**。

    ⚠️ `ssh_run.py` 会在输出末尾追加 `[exit code: N]` 之类的标记行，
    第一版直接 `int(out.strip().splitlines()[-1])` 就吃到那行 ⇒
    `ValueError: invalid literal for int(): '[exit code: 0]'`
    —— 拼接因此失败，但**数据其实完整传上去了**（白等 21 分钟）。
    """
    for line in reversed(out.strip().splitlines()):
        s = line.strip()
        if s.isdigit():
            return int(s)
    return 0


def upload(local: pathlib.Path, remote: str) -> bool:
    total = local.stat().st_size
    say(f"  上传 {local.name} · {total / 2**20:.0f} MB · {N} 段并行")

    #: ⭐ **断点续传**：远端已有同尺寸文件就跳过。
    #: 这条是必需的 —— 这轮已经被打断两次（8 连接被拒、机器重启），
    #: 每次都从头传就是白烧几个小时。判据只用**字节数**，
    #: 因为 ssh 侧的 md5 要额外跑一遍全文件，代价和收益不成比例。
    rc, out = ssh(f"stat -c %s {remote} 2>/dev/null || echo 0", 120)
    have = _last_int(out)
    if have == total and total > 0:
        say(f"  ⏭ 远端已有完整文件（{have:,} B == {total:,} B），跳过")
        return True
    if have:
        say(f"  ⚠️ 远端有半截（{have:,} / {total:,} B）—— 重新传这一块")

    tmpdir = pathlib.Path(r"D:\my_projects\_upload_parts")
    tmpdir.mkdir(exist_ok=True)
    parts = []
    step = total // N + 1
    t0 = time.time()
    with open(local, "rb") as fh:
        for i in range(N):
            off = i * step
            if off >= total:
                break
            fh.seek(off)
            data = fh.read(step)
            p = tmpdir / f"{local.name}.part{i:02d}"
            p.write_bytes(data)
            parts.append(p)
    say(f"  切出 {len(parts)} 段：" +
        " · ".join(f"{p.stat().st_size/2**20:.0f}MB" for p in parts))

    #: ⚠️ **每个文件用独立的远端临时目录**。
    #: 第一版所有任务共用 `/root/autodl-tmp/_up`，而且启动时 `rm -f _up/*` ——
    #: 两个文件同时传时**互相把对方的进度删掉**（实测：`_up` 从 1.3 GB 掉回 127 MB）。
    updir = f"/root/autodl-tmp/_up_{local.name.replace('.', '_')}"
    rc, out = ssh(f"mkdir -p {updir} && rm -f {updir}/*", 120)
    if rc != 0:
        say(f"  ✗ 远端建目录失败：{out[-120:]}")
        return False

    def one(p: pathlib.Path) -> bool:
        r, o = put(p, f"{updir}/{p.name}")
        if r != 0:
            say(f"  ✗ {p.name} 失败：{o[-100:]}")
            return False
        return True

    with ThreadPoolExecutor(max_workers=N) as ex:
        oks = list(ex.map(one, parts))
    if not all(oks):
        return False
    el = time.time() - t0
    say(f"  4 段到位 {el:.0f}s · 有效 {(total/2**20)/max(el,1):.2f} MB/s")

    names = " ".join(p.name for p in parts)
    rc, out = ssh(f"cd {updir} && cat {names} > {remote} && "
                  f"stat -c %s {remote}", 1800)
    if rc != 0:
        say(f"  ✗ 拼接失败：{out[-150:]}")
        return False
    got = _last_int(out)
    if got != total:
        say(f"  ✗ **字节数不符**：本地 {total} ≠ 远端 {got}（不猜，直接停）")
        return False
    say(f"  ✓ 拼接完成且字节数一致：{got:,} B")
    ssh(f"rm -rf {updir}", 120)
    for p in parts:
        p.unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    srcs = sys.argv[2:]
    if not srcs:
        print("用法: _parallel_put.py <env> <本地文件...>")
        sys.exit(2)
    ssh("mkdir -p /root/autodl-tmp/mnbvc_clean", 120)
    ok = True
    for s in srcs:
        p = pathlib.Path(s)
        if not p.is_file():
            say(f"  ✗ 没有 {s}")
            ok = False
            continue
        if not upload(p, f"/root/autodl-tmp/mnbvc_clean/{p.name}"):
            ok = False
            break
    say("✅ 全部完成" if ok else "❌ 有失败，停")
    sys.exit(0 if ok else 3)
