# -*- coding: utf-8 -*-
"""重做 code_add：这次用「真脏 token id」过滤（2026-11-14 23:05）

上一版清洗是无效的（token_to_id 查不到）。实测脏字符的 id：
    U+FFFD → 12455   ·   NUL(\x00) → 192
这里把 C0 控制字符（\x00-\x1f 去掉 \n\t\r）+ U+FFFD + 常见替换符都映射成 id，
做块级过滤后再去重、再抽样。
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


def bad_ids(tok: Tokenizer) -> set[int]:
    ids = set()
    chars = [chr(c) for c in range(0x00, 0x20)] + ["\ufffd", "\u0000"]
    for ch in chars:
        if ch in "\n\t\r":
            continue
        e = tok.encode(ch).ids
        if len(e) <= 2:            #: 单/双 token 的控制字符才算（多了就不是控制符）
            ids.update(e)
    return ids


def main() -> int:
    tok = Tokenizer.from_file(TOK)
    bad = bad_ids(tok)
    names = {i: tok.id_to_token(i) for i in sorted(bad)[:12]}
    print("脏 token ids:", len(bad), "· 例:", names)

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "code_add-000.bin"
    seen: set = set()
    total = 0
    stats = {}
    rng = random.Random(20261115)
    with out.open("wb") as fo:
        for name, target in PLAN.items():
            files = sorted(p for p in (ROOT / name).glob("*.bin") if p.stat().st_size > 0)
            arrs = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
            lens = [len(a) // CHUNK for a in arrs]
            got = drop_dup = drop_dirty = tries = 0
            while got < target and tries < target // CHUNK * 12:
                tries += 1
                ai = rng.randrange(len(arrs))
                idx = rng.randrange(0, max(1, lens[ai]))
                row = np.asarray(arrs[ai][idx * CHUNK:(idx + 1) * CHUNK])
                if len(row) < CHUNK:
                    continue
                if bad and np.isin(row, list(bad)).any():
                    drop_dirty += 1
                    continue
                h = hash(row.tobytes())
                if h in seen:
                    drop_dup += 1
                    continue
                seen.add(h)
                fo.write(row.astype(np.uint16).tobytes())
                got += CHUNK
            total += got
            stats[name] = {"tokens": got, "dup": drop_dup, "dirty": drop_dirty, "tries": tries}
            print(f"{name:<10} 收 {got/1e9:.3f}B · 去重丢 {drop_dup:,} 块 · "
                  f"脏块丢 {drop_dirty:,}（{drop_dirty/max(1,tries)*100:.2f}%）· 尝试 {tries:,}",
                  flush=True)

    (OUT / "state.json").write_text(json.dumps(
        {"tokens": total, "shards": [out.name], "source": "dl_code+dl_code2",
         "note": "块级去重 + 真脏 token 过滤", "bad_ids": sorted(bad), "stats": stats},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写出 {out} · {total/1e9:.3f}B · {out.stat().st_size/1024**3:.1f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
