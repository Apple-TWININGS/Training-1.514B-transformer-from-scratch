# -*- coding: utf-8 -*-
"""并行多流下载：单流只有 ~137 KB/s，但 AutoDL 的限制通常是**单连接**，多流能叠。

做法：把远端文件按字节切成 N 段，每段一个 SFTP 连接读，写进同一个文件的对应偏移，
最后校验总大小。断点续传：先看 `.part` 已有多少，只补缺的部分。

用法：
    python ops/par_download.py --env gpu.env.oldbox \
        --remote /root/autodl-tmp/n336/N336.latest.pt \
        --local checkpoints/n336/N336.latest.pt --streams 8
"""
from __future__ import annotations

import argparse
import pathlib
import threading
import time

ENV = {"gpu.env.oldbox": r"D:\my_projects\_dsh_gpu\gpu.env.oldbox",
       "gpu.env.nma1b": r"D:\my_projects\_dsh_gpu\gpu.env.nma1b",
       "gpu.env.b1b": r"D:\my_projects\_dsh_gpu\gpu.env.b1b"}


def load_env(name: str) -> dict:
    d = {}
    for line in pathlib.Path(ENV[name]).read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip()
    return {"host": d["GPU_HOST"], "port": int(d["GPU_PORT"]),
            "user": d["GPU_USER"], "password": d["GPU_PASS"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=list(ENV))
    ap.add_argument("--remote", required=True)
    ap.add_argument("--local", required=True)
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=16)
    a = ap.parse_args()

    import paramiko
    cfg = load_env(a.env)

    def conn():
        tr = paramiko.Transport((cfg["host"], cfg["port"]))
        tr.connect(username=cfg["user"], password=cfg["password"])
        return tr, paramiko.SFTPClient.from_transport(tr)

    tr0, sf0 = conn()
    size = sf0.stat(a.remote).st_size
    sf0.close()
    tr0.close()
    dst = pathlib.Path(a.local)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        part.unlink()
        have = 0
    #: ⚠️ 先把 .part 建出来并按目标大小扩容：并发 worker 用 r+b 模式，
    #: 文件不存在会 FileNotFoundError（第一版就栽在这）。
    part.parent.mkdir(parents=True, exist_ok=True)
    if not part.is_file():
        part.write_bytes(b"")
    with part.open("r+b") as f:
        if f.seek(0, 2) < size:
            f.truncate(size)
    print(f"{size/1e9:.2f} GB · 已有 {have/1e6:.0f} MB · {a.streams} 流并发", flush=True)

    chunk = a.chunk_mb * 1024 * 1024
    ranges = [(off, min(off + chunk - 1, size - 1))
              for off in range(have, size, chunk)]
    lock = threading.Lock()
    done = {"bytes": have}
    t0 = time.time()

    def worker(chunk_list: list[tuple[int, int]]) -> None:
        try:
            tr, sf = conn()
            with part.open("r+b") as f:
                for off, end in chunk_list:
                    buf = sf.open(a.remote, "rb")
                    buf.seek(off)
                    remain = end - off + 1
                    while remain > 0:
                        data = buf.read(min(1 << 20, remain))
                        if not data:
                            break
                        with lock:
                            f.seek(off)
                            f.write(data)
                            done["bytes"] += len(data)
                            off += len(data)
                            remain -= len(data)
                    buf.close()
            sf.close()
            tr.close()
        except Exception as exc:                       # noqa: BLE001
            print("  ✗ 流失败:", type(exc).__name__, str(exc)[:60], flush=True)

    #: 轮转分配，避免某条流拿到一大串连续块
    buckets = [ranges[i::a.streams] for i in range(a.streams)]
    threads = [threading.Thread(target=worker, args=(b,)) for b in buckets if b]
    for th in threads:
        th.start()
    while any(th.is_alive() for th in threads):
        time.sleep(15)
        el = max(1e-6, time.time() - t0)
        print(f"  {done['bytes']/1e6:7.0f}/{size/1e6:.0f} MB · "
              f"{(done['bytes']-have)/1e6/el:.2f} MB/s", flush=True)
    for th in threads:
        th.join()

    if part.stat().st_size != size:
        print(f"✗ 大小不符 {part.stat().st_size} != {size}")
        return 1
    part.replace(dst)
    print(f"✓ {dst} · {(size-have)/1e6/max(1e-6,time.time()-t0):.2f} MB/s · "
          f"{(time.time()-t0)/60:.1f} 分钟")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
