# -*- coding: utf-8 -*-
"""把三批新料拼成一个 corpus 目录（硬链，零拷贝），供 _dedup5.py sig 使用"""
import json
import os
import pathlib

T = pathlib.Path("/root/autodl-tmp")
SRC = T / "corpus-add-1026"
OUT = T / "corpus-new"
PROFILES = ["math_arxiv", "humanities_en", "book_cs"]

OUT.mkdir(exist_ok=True)
prof = {}
total = 0
for name in PROFILES:
    d = SRC / name
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    tok = int(m.get("train_tokens") or m.get("tokens") or 0)
    bins = sorted(d.glob("*.bin"))
    od = OUT / name
    od.mkdir(exist_ok=True)
    shards = []
    for b in bins:
        dst = od / b.name
        if not dst.exists():
            os.link(b, dst)
        shards.append({"file": b.name, "tokens": b.stat().st_size // 2})
    prof[name] = {"train_tokens": tok, "shards": shards, "origin": "add-1026"}
    total += tok
    print(f"{name}: {tok:,} token · {len(shards)} shard", flush=True)

payload = {"eos": 1, "vocab_size": 32768,
           "tokenizer": "/root/autodl-tmp/tok_ab/zh32k.json",
           "corpus_version": "new-1028",
           "profiles": prof, "total_train_tokens": total}
(OUT / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
print(f"合计 {total:,} token → {OUT}")
