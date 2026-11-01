# -*- coding: utf-8 -*-
"""训练完工后**自动把权重拉回 E 盘**（用户定的规矩：下次训练好直接拉回来）。

用法：
    python ops/pull_ckpt.py --env gpu.env.oldbox \
        --remote /root/autodl-tmp/n336/N336S.pt \
        --local-dir E:\\backup\\models-n336

行为：
1. 先比大小，本地已有同尺寸文件就跳过（可重复跑）；
2. 传输写 `.part`，完成后 `os.replace`，避免半截文件冒充成品；
3. 拉完写 `_MANIFEST.json`（字节数 + sha256 前 16 位），作为"这份权重就是训练产物"的证据。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

ENV_FILES = {"gpu.env.oldbox": r"D:\my_projects\_dsh_gpu\gpu.env.oldbox",
             "gpu.env.nma1b": r"D:\my_projects\_dsh_gpu\gpu.env.nma1b",
             "gpu.env.b1b": r"D:\my_projects\_dsh_gpu\gpu.env.b1b"}


def load_env(name: str) -> dict:
    d = {}
    for line in pathlib.Path(ENV_FILES[name]).read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip()
    return {"host": d["GPU_HOST"], "port": int(d["GPU_PORT"]),
            "user": d["GPU_USER"], "password": d["GPU_PASS"]}


def sha16(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=list(ENV_FILES))
    ap.add_argument("--remote", required=True)
    ap.add_argument("--local-dir", required=True)
    a = ap.parse_args()

    import paramiko
    cfg = load_env(a.env)
    tr = paramiko.Transport((cfg["host"], cfg["port"]))
    tr.connect(username=cfg["user"], password=cfg["password"])
    sf = paramiko.SFTPClient.from_transport(tr)
    size = sf.stat(a.remote).st_size
    dst_dir = pathlib.Path(a.local_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / pathlib.Path(a.remote).name

    print(f"{a.remote} → {dst}  ({size/1e9:.2f} GB)")
    if dst.is_file() and dst.stat().st_size == size:
        print("  已存在且大小一致，跳过传输")
    else:
        tmp = dst.with_name(dst.name + ".part")
        t0 = 0.0
        with sf.open(a.remote, "rb") as r, tmp.open("wb") as w:
            t0 = time.time()
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                w.write(b)
        if tmp.stat().st_size != size:
            print(f"✗ 大小不符 {tmp.stat().st_size} != {size}")
            return 1
        tmp.replace(dst)
        el = max(1e-6, time.time() - t0)
        print(f"  完成 · {size/1e6/el:.1f} MB/s · {el:.0f}s")

    man = dst_dir / "_MANIFEST.json"
    recs = json.loads(man.read_text(encoding="utf-8")) if man.is_file() else {"files": []}
    recs["files"] = [r for r in recs["files"] if r["file"] != dst.name]
    recs["files"].append({"file": dst.name, "bytes": dst.stat().st_size,
                          "sha256_16": sha16(dst), "remote": a.remote,
                          "pulled_at": time.strftime("%F %T")})
    man.write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    sf.close()
    tr.close()
    print(f"✓ 清单已更新：{man}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
