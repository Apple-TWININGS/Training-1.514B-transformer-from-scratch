# -*- coding: utf-8 -*-
"""How much of the zh-wiki raw wikitext survives dropping markup, and what it costs
in tokens with the project 65k tokenizer.

Cleaning rules (deliberately simple, they mimic a typical pretrain cleaner):
  * drop {{...}} templates (nested-aware), <ref>...</ref>, <!--...-->, <...> tags
  * drop tables {| ... |}
  * turn [[a|b]] -> b, [[a]] -> a, [url text] -> text
  * collapse blank lines
Report both raw and cleaned chars/tokens so the report can give an interval.
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _net

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TOK = os.path.join(ROOT, "checkpoints", "_sft250m", "n336", "tokenizer65k", "tokenizer.json")
BASE = ("https://datasets-server.huggingface.co/rows?dataset=wikimedia/wikipedia"
        "&config=20231101.zh&split=train")
OFFSETS = [0, 200_000, 500_000, 800_000, 1_100_000, 1_380_000]

RE_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
RE_REF = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", re.S)
RE_TAG = re.compile(r"<[^>]+>")
RE_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
RE_LINK = re.compile(r"\[\[([^\]|]*)\|([^\]]*)\]\]|\[\[([^\]]*)\]\]")
RE_EXTLINK = re.compile(r"\[https?://[^\s\]]+ ([^\]]*)\]")


def clean(text: str) -> str:
    for _ in range(4):                      # templates nest
        text = RE_TEMPLATE.sub("", text)
    text = RE_REF.sub("", text)
    text = RE_TABLE.sub("", text)
    text = RE_LINK.sub(lambda m: m.group(2) or m.group(3) or "", text)
    text = RE_EXTLINK.sub(lambda m: m.group(1), text)
    text = RE_TAG.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main() -> None:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)

    rows = []
    for off in OFFSETS:
        path = _net._cache_path(f"{BASE}&offset={off}&length=100", ".txt")
        if not os.path.exists(path):
            # fetch only if a previous run did not cache this offset
            _net.fetch(f"{BASE}&offset={off}&length=100", timeout=90)
        data = json.loads(open(path, encoding="utf-8").read())
        rows += [item["row"].get("text", "") for item in data.get("rows", [])]

    raw_c = sum(len(t) for t in rows)
    clean_c = sum(len(clean(t)) for t in rows)
    sub = rows[:300]
    raw_t = sum(len(tok.encode(t, add_special_tokens=False).ids) for t in sub)
    cln_t = sum(len(tok.encode(clean(t), add_special_tokens=False).ids) for t in sub)
    raw_cs = sum(len(t) for t in sub)
    cln_cs = sum(len(clean(t)) for t in sub)

    out = {
        "rows": len(rows), "rows_tokenized": len(sub),
        "raw_chars": raw_c, "clean_chars": clean_c,
        "clean_keep_ratio": round(clean_c / raw_c, 4),
        "raw_tokens_per_char": round(raw_t / raw_cs, 4),
        "clean_tokens_per_char": round(cln_t / cln_cs, 4),
        "note": "same zh-wiki 20231101.zh rows API sample as _sample_wiki_text.py",
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    _net.save("wiki_clean_ratio.json", out)


if __name__ == "__main__":
    main()
