# -*- coding: utf-8 -*-
"""把 mnbvc_clean 正式加入验证集（约 500 窗）（2026-11-13）

背景：全局 val 索引里没有 mnbvc_clean 桶（0 窗口），该桶一直只有训练 batch loss 可看，
导致「loss 4.09 是不是退化」无法判断。

做法：
  ① 从 corpus-v21/mnbvc_clean 各分片的**尾部 15%** 抽 500 个 1024-token 窗口
     （尾部采样是为了降低与训练流撞车的概率；项目本身没有严格 holdout）
  ② 追加到 val.bin 末尾（不动已有偏移，索引里新增条目）
  ③ 写回 val_index_clean.json（先备份）
"""
from __future__ import annotations

import glob
import json
import os
import shutil

import numpy as np

VAL_BIN = "/root/autodl-tmp/val/v21b/val.bin"
VAL_INDEX = "/root/autodl-tmp/val/v21b/val_index_clean.json"
MNBVC_DIR = "/root/autodl-tmp/corpus-v21/mnbvc_clean"
N_WINDOWS = 500
WIN = 1024
TAIL_FRAC = 0.15


def main():
    files = sorted(glob.glob(os.path.join(MNBVC_DIR, "**", "*.bin"), recursive=True))
    if not files:
        raise SystemExit("找不到 mnbvc_clean 分片")
    rng = np.random.default_rng(20261113)

    idx = json.load(open(VAL_INDEX, encoding="utf-8"))
    have = sum(1 for d in idx if d.get("bucket") == "mnbvc_clean")
    print(f"索引现有 {len(idx):,} 条 · 其中 mnbvc_clean {have} 条")
    if have >= N_WINDOWS:
        print("已有足够窗口，退出")
        return

    base = os.path.getsize(VAL_BIN)
    assert base % 2 == 0
    base_tok = base // 2

    need = N_WINDOWS - have
    #: 每个分片按尾部区间取，最多取若干个
    per_file = max(1, need // len(files) + 1)
    new_entries = []
    appended = 0
    with open(VAL_BIN, "ab") as out:
        for f in files:
            if appended >= need:
                break
            d = np.memmap(f, dtype=np.uint16, mode="r")
            n = len(d)
            if n < WIN + 4:
                continue
            lo = int(n * (1 - TAIL_FRAC))
            if lo >= n - WIN - 2:
                lo = max(0, n - WIN - 2 - 1)
            for _ in range(per_file):
                if appended >= need:
                    break
                off = int(rng.integers(lo, n - WIN - 2))
                out.write(np.asarray(d[off:off + WIN + 1]).tobytes())
                new_entries.append({"bucket": "mnbvc_clean",
                                    "off": base_tok + appended * (WIN + 1),
                                    "n_tokens": WIN + 1,
                                    "src": os.path.basename(f)})
                appended += 1

    print(f"追加 {appended} 窗 × {WIN} token = {appended * WIN:,} token")
    shutil.copy2(VAL_INDEX, VAL_INDEX + ".bak-20261113")
    idx.extend(new_entries)
    json.dump(idx, open(VAL_INDEX, "w", encoding="utf-8"), ensure_ascii=False)
    n_after = sum(1 for d in idx if d.get("bucket") == "mnbvc_clean")
    print(f"索引已更新：{len(idx):,} 条 · mnbvc_clean {n_after} 条")
    print(f"val.bin {base/2**20:.1f} MB → {os.path.getsize(VAL_BIN)/2**20:.1f} MB")


if __name__ == "__main__":
    main()
