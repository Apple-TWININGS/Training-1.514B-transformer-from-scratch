# -*- coding: utf-8 -*-
"""桶内外去重审计：code（现有）↔ dl_code ↔ dl_code2（2026-11-14 21:55）

做法：把每个 bin 切成 256-token 的块，块内容做哈希，
      统计「dl_code 里有多少块已出现在 code 里」「dl_code2 有多少块与 dl_code/code 重合」。
      这是近似去重（块级），精度足够做配额决策。
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path("/root/autodl-tmp/corpus-v21")
CHUNK = 256
TARGETS = {
    "code": "existing",
    "dl_code": "candidate",
    "dl_code2": "candidate",
}


def chunk_hashes(files, seen: set | None = None, limit_chunks: int | None = None):
    """逐块产出 (hash, 是否已在 seen 里)；顺便把 hash 加进 seen。"""
    n = dup = 0
    for f in files:
        try:
            a = np.memmap(f, dtype=np.uint16, mode="r")
        except Exception:
            continue
        m = len(a) // CHUNK
        arr = np.asarray(a[: m * CHUNK]).reshape(m, CHUNK)
        for row in arr:
            h = hash(row.tobytes())
            n += 1
            if seen is not None and h in seen:
                dup += 1
            else:
                if seen is not None:
                    seen.add(h)
            if limit_chunks and n >= limit_chunks:
                return n, dup
    return n, dup


def main() -> int:
    seen: set = set()
    report = {}
    for name, kind in TARGETS.items():
        files = sorted(p for p in (ROOT / name).glob("*.bin")
                       if p.exists() and p.stat().st_size > 0)
        if not files:
            print(f"{name}: 无 bin，跳过")
            continue
        total_tok = sum(p.stat().st_size for p in files) // 2
        n, dup = chunk_hashes(files, seen)
        rate = dup / max(1, n)
        report[name] = {"tokens": total_tok, "chunks": n, "dup": dup, "dup_rate": rate}
        print(f"{name:<10} {total_tok/1e9:7.3f}B token · {n:>9,} 块 · "
              f"与前面所有桶重复 {dup:>8,} ({rate*100:5.2f}%)", flush=True)
    (pathlib.Path("/root/_dedup_report.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n结论：")
    for k, v in report.items():
        uniq = (1 - v["dup_rate"]) * v["tokens"]
        print(f"  {k:<10} 唯一约 {uniq/1e9:.3f}B（{100*(1-v['dup_rate']):.1f}% 干净）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
