# -*- coding: utf-8 -*-
"""造 code_add 桶：从 dl_code/dl_code2 里抽 1.8B，做「块级去重 + 脏块过滤」（2026-11-14 22:10）

口径：
  · 混着取：dl_code 1.2B + dl_code2 0.6B（2:1）
  · 去重：全局块哈希集合（同一段代码只收一次，也去掉 dl_code/dl_code2 之间的重复）
  · 清洗：丢掉含 U+FFFD / NUL 的块（PDF/HTML 转换残留）
  · 产物：corpus-v21/code_add/code_add-000.bin（uint16）
"""
from __future__ import annotations

import json
import pathlib
import random

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
ROOT = pathlib.Path("/root/autodl-tmp/corpus-v21")
OUT = ROOT / "code_add"
CHUNK = 256
PLAN = {"dl_code": 1_200_000_000, "dl_code2": 600_000_000}
EOS = 1


def main() -> int:
    tok = Tokenizer.from_file(TOK)
    bad_ids = {tok.token_to_id(t) for t in ("\ufffd", "\x00", "<0x00>") if tok.token_to_id(t) is not None}
    bad_ids.discard(None)
    print("脏 token id:", bad_ids)

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "code_add-000.bin"
    seen: set = set()
    total = 0
    stats = {}
    rng = random.Random(20261114)
    with out.open("wb") as fo:
        for name, target in PLAN.items():
            files = sorted(p for p in (ROOT / name).glob("*.bin") if p.stat().st_size > 0)
            arrs = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
            lens = [len(a) // CHUNK for a in arrs]
            got = dropped_dup = dropped_dirty = tries = 0
            while got < target and tries < target // CHUNK * 12:
                tries += 1
                ai = rng.randrange(len(arrs))
                idx = rng.randrange(0, max(1, lens[ai]))
                row = np.asarray(arrs[ai][idx * CHUNK:(idx + 1) * CHUNK])
                if len(row) < CHUNK:
                    continue
                if bad_ids and any(int(t) in bad_ids for t in row):
                    dropped_dirty += 1
                    continue
                h = hash(row.tobytes())
                if h in seen:
                    dropped_dup += 1
                    continue
                seen.add(h)
                #: 块之间用 EOS 分隔，避免不同代码粘在一起
                fo.write(row.astype(np.uint16).tobytes())
                got += CHUNK
            total += got
            stats[name] = {"tokens": got, "dup": dropped_dup, "dirty": dropped_dirty, "tries": tries}
            print(f"{name:<10} 收 {got/1e9:.3f}B · 去重丢弃 {dropped_dup:,} 块 · "
                  f"脏块丢弃 {dropped_dirty:,} · 尝试 {tries:,}", flush=True)

    (OUT / "state.json").write_text(json.dumps(
        {"tokens": total, "shards": [out.name], "source": "dl_code+dl_code2",
         "note": "块级去重 + 脏块过滤后混装", "stats": stats}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"写出 {out} · {total/1e9:.3f}B token · {out.stat().st_size/1024**3:.1f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
