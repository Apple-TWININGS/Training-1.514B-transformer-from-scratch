# -*- coding: utf-8 -*-
"""把过滤后的分片打包成训练用的长文 token 流（2026-11-26）。

输入：目录里若干 .bin（uint16 token 流），已是过滤后的文档拼接。
输出：`train.bin` + `val.bin`，按 2048-token 窗随机抽样到目标 token 数。

用法：
  python ops/data/_pack_longform.py --in corpus-v23/books_zh2 --out corpus-v23/books_zh2_packed --tokens 250000000
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

WINDOW = 2048


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=250_000_000)
    ap.add_argument("--val-tokens", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    src = pathlib.Path(a.inp)
    files = sorted(src.glob("*.bin"))
    if not files:
        raise SystemExit(f"{src} 里没有 .bin")
    arrs = [np.fromfile(str(p), dtype=np.uint16) for p in files]
    total = sum(x.size for x in arrs)
    print(f"输入 {len(files)} 文件 / {total/1e6:.1f}M token")
    rng = np.random.default_rng(a.seed)
    #: 每个窗口后插一个 <|eos|>(1)，让 8K CPT 看到文档边界（ultrafine 原始流没有 EOS）
    EOS = np.uint16(1)
    # 每个文件独立打乱窗序，避免文件顺序偏差
    wins = []
    for arr in arrs:
        n = arr.size // WINDOW
        idx = rng.permutation(n)
        for i in idx:
            wins.append(np.concatenate([arr[i * WINDOW:(i + 1) * WINDOW], np.array([EOS], dtype=np.uint16)]))
    need = a.tokens + a.val_tokens
    if need > total:
        print(f"⚠️ 需要 {need/1e6:.1f}M > 可用 {total/1e6:.1f}M，按可用量打包")
        need = total
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    packs = []
    got = 0
    for w in wins:
        if got + WINDOW > need:
            break
        packs.append(w)
        got += w.size
    all_arr = np.concatenate(packs)
    n_val = min(a.val_tokens, all_arr.size // 10)
    val, train = all_arr[:n_val], all_arr[n_val:]
    train.tofile(str(out / "train.bin"))
    val.tofile(str(out / "val.bin"))
    meta = {"tokens_train": int(train.size), "tokens_val": int(val.size),
            "files": len(files), "window": WINDOW, "src": str(src)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
