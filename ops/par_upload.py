# -*- coding: utf-8 -*-
"""**并行分片上传**：本机 → 盒子（单流只有 ~30 KB/s，多流能到几百 KB/s）。

做法：把本地文件按字节切成 N 段，每段一个 SFTP 连接写成 `远端.partN`（顺序写，不随机 seek），
最后在远端 `cat part0 part1 ... > 目标` 再删分片。断点续传：已存在的 partN 会跳过。

用法：
    python ops/par_upload.py --env gpu.env.oldbox \
        --local checkpoints/n336/N336S.pt --remote /root/autodl-tmp/n336/N336S.pt --streams 8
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
    ap.add_argument("--local", required=True)
    ap.add_argument("--remote", required=True)
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=32)
    a = ap.parse_args()

    import paramiko
    cfg = load_env(a.env)

    def conn():
        tr = paramiko.Transport((cfg["host"], cfg["port"]))
        tr.connect(username=cfg["user"], password=cfg["password"])
        return tr, paramiko.SFTPClient.from_transport(tr)

    src = pathlib.Path(a.local)
    size = src.stat().st_size
    chunk = a.chunk_mb * 1024 * 1024
    ranges = [(o, min(o + chunk, size)) for o in range(0, size, chunk)]
    print(f"{size/1e9:.2f} GB · {a.streams} 流 · {len(ranges)} 片")

    done = {"bytes": 0}
    lock = threading.Lock()
    t0 = time.time()

    def worker(my: list[tuple[int, int]]) -> None:
        try:
            tr, sf = conn()
            for i, (start, end) in enumerate(my):
                part = f"{a.remote}.part{start}"
                #: 断点续传：远端已有同尺寸分片就跳过
                try:
                    if sf.stat(part).st_size == end - start:
                        with lock:
                            done["bytes"] += end - start
                        continue
                except FileNotFoundError:
                    pass
                with src.open("rb") as f, sf.open(part, "wb") as out:
                    f.seek(start)
                    left = end - start
                    while left > 0:
                        buf = f.read(min(1 << 20, left))
                        if not buf:
                            break
                        out.write(buf)
                        left -= len(buf)
                        with lock:
                            done["bytes"] += len(buf)
            sf.close()
            tr.close()
        except Exception as exc:                       # noqa: BLE001
            print("  ✗ 流失败:", type(exc).__name__, str(exc)[:60], flush=True)

    threads = [threading.Thread(target=worker, args=(ranges[i::a.streams],)) for i in range(a.streams)]
    for th in threads:
        th.start()
    while any(th.is_alive() for th in threads):
        time.sleep(20)
        el = max(1e-6, time.time() - t0)
        print(f"  {done['bytes']/1e6:7.0f}/{size/1e6:.0f} MB · {done['bytes']/1e6/el:.2f} MB/s", flush=True)
    for th in threads:
        th.join()

    #: 远端拼接
    tr, sf = conn()
    parts = [f"{a.remote}.part{o}" for o, _ in ranges]
    cmd = "cat " + " ".join(parts) + f" > {a.remote} && rm -f " + " ".join(parts)
    chan = tr.open_session()
    chan.exec_command(cmd)
    rc = chan.recv_exit_status()
    total = sf.stat(a.remote).st_size if rc == 0 else 0
    sf.close()
    tr.close()
    print(f"拼接 rc={rc} · 远端大小 {total/1e9:.2f} GB · {(time.time()-t0)/60:.1f} 分钟")
    return 0 if total == size else 1


if __name__ == "__main__":
    raise SystemExit(main())
