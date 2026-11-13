# -*- coding: utf-8 -*-
"""mnbvc_clean 独立验证集（不碰 val_index_clean.json）（2026-11-13）

背景：全局 val 索引里没有 mnbvc_clean（0 窗口），该桶只能看训练 batch loss。
上一版我往 val_index_clean.json 里追加，改坏了 schema（缺 shard），导致训练启动 KeyError。
本版改为**完全独立**的两个文件：
  /root/autodl-tmp/val/mnbvc/val_mnbvc.bin     （uint16，窗口首尾相接）
  /root/autodl-tmp/val/mnbvc/index.json        （[{off, n_tokens, shard, hash}]）
不动任何训练/评测现有索引。
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os

import numpy as np

OUT_DIR = "/root/autodl-tmp/val/mnbvc"
SRC = "/root/autodl-tmp/corpus-v21/mnbvc_clean"
N_WINDOWS = 500
WIN = 1024
TAIL_FRAC = 0.15


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SRC, "**", "*.bin"), recursive=True))
    if not files:
        raise SystemExit("找不到 mnbvc_clean 分片")
    rng = np.random.default_rng(20261113)
    per_file = max(1, N_WINDOWS // len(files) + 1)

    idx = []
    written = 0
    with open(os.path.join(OUT_DIR, "val_mnbvc.bin"), "wb") as out:
        for f in files:
            if written >= N_WINDOWS:
                break
            d = np.memmap(f, dtype=np.uint16, mode="r")
            n = len(d)
            if n < WIN + 4:
                continue
            lo = int(n * (1 - TAIL_FRAC))
            for _ in range(per_file):
                if written >= N_WINDOWS:
                    break
                off = int(rng.integers(lo, n - WIN - 2))
                seg = np.asarray(d[off:off + WIN + 1])
                out.write(seg.tobytes())
                h = hashlib.sha1(seg.tobytes()).hexdigest()[:16]
                idx.append({"off": written * (WIN + 1), "n_tokens": WIN + 1,
                            "shard": f, "src_off": off, "hash": h,
                            "bucket": "mnbvc_clean", "profile": "mnbvc_clean"})
                written += 1

    json.dump(idx, io.open(os.path.join(OUT_DIR, "index.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    size = os.path.getsize(os.path.join(OUT_DIR, "val_mnbvc.bin"))
    print(f"窗口 {written} · {written*WIN:,} token · {size/2**20:.1f} MB")
    print(f"目录 {OUT_DIR}")
    print(f"分片覆盖 {len({x['shard'] for x in idx})} 个")


if __name__ == "__main__":
    main()
