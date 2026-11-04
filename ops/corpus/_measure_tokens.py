# -*- coding: utf-8 -*-
"""Measure the real chars->token ratio of the project tokenizer on the zh-wiki sample.

Tokenizer: checkpoints/_sft250m/n336/tokenizer65k/tokenizer.json
           md5 d35c190f4e43d3ce8c15b1fb470ddb77 == the vocab-65536 production tokenizer
           referenced by research/tok65k.py (research/tok65k.py hard-codes that md5).

Reads only the on-disk row responses cached by _sample_wiki_text.py (no network),
rebuilds the text sample, encodes it, and prints tokens/char.
"""
from __future__ import annotations

import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _net

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TOK = os.path.join(ROOT, "checkpoints", "_sft250m", "n336", "tokenizer65k", "tokenizer.json")
BASE = ("https://datasets-server.huggingface.co/rows?dataset=wikimedia/wikipedia"
        "&config=20231101.zh&split=train")
OFFSETS = [0, 50_000, 100_000, 200_000, 300_000, 400_000, 500_000,
           650_000, 800_000, 950_000, 1_100_000, 1_200_000, 1_300_000, 1_380_000]
OUT = os.path.join(_net.CACHE, "wiki_rows_full.jsonl")


def rebuild() -> list[dict]:
    rows = []
    for off in OFFSETS:
        path = _net._cache_path(f"{BASE}&offset={off}&length=100", ".txt")
        if not os.path.exists(path):
            continue
        data = json.loads(open(path, encoding="utf-8").read())
        for item in data.get("rows", []):
            r = item["row"]
            rows.append({"offset": off, "title": r.get("title", ""), "text": r.get("text", "")})
    return rows


def main() -> None:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    rows = rebuild()
    if not rows:
        raise SystemExit("no cached rows; run _sample_wiki_text.py first")

    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"offset": r["offset"], "title": r["title"],
                                 "chars": len(r["text"])}, ensure_ascii=False) + "\n")

    chars = tokens = 0
    ratios = []
    for r in rows:
        text = r["text"]
        n_tok = len(tok.encode(text, add_special_tokens=False).ids)
        chars += len(text)
        tokens += n_tok
        if text:
            ratios.append(n_tok / len(text))

    out = {
        "tokenizer": "checkpoints/_sft250m/n336/tokenizer65k/tokenizer.json",
        "tokenizer_md5": "d35c190f4e43d3ce8c15b1fb470ddb77",
        "vocab": tok.get_vocab_size(),
        "rows_encoded": len(rows),
        "chars": chars,
        "tokens": tokens,
        "tokens_per_char": round(tokens / chars, 4),
        "chars_per_token": round(chars / tokens, 4),
        "per_row_tokens_per_char_median": round(statistics.median(ratios), 4),
        "note": "raw wikitext (templates/refs/tables included), same text the HF dataset exposes",
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    _net.save("wiki_token_ratio.json", out)


if __name__ == "__main__":
    main()
