# -*- coding: utf-8 -*-
"""Sample a handful of 殆知阁 files to measure bytes/char, punctuation share and the
real tokens/char of the project 65k tokenizer on classical Chinese.

Only ~5 files are downloaded (a few MB total), picked to span the 十藏 (经史子集...)
and a size range. Everything is cached in ops/corpus/_cache/.
"""
from __future__ import annotations

import collections
import json
import os
import sys
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _net

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TOK = os.path.join(ROOT, "checkpoints", "_sft250m", "n336", "tokenizer65k", "tokenizer.json")
REPO = "garychowcmu/daizhigev20"
TREE = f"https://api.github.com/repos/{REPO}/git/trees/master?recursive=1"
RAW = f"https://raw.githubusercontent.com/{REPO}/master/"
N_FILES = 6
MIN_SZ, MAX_SZ = 60_000, 1_500_000


def main() -> None:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)

    tree = _net.fetch_json(TREE, min_interval=1.0, timeout=90)
    blobs = [t for t in tree["tree"] if t["type"] == "blob" and t["path"].endswith(".txt")]

    buckets: dict[str, list[dict]] = collections.defaultdict(list)
    for b in blobs:
        buckets[b["path"].split("/")[0]].append(b)

    picks: list[dict] = []
    for top in sorted(buckets):
        cand = [b for b in buckets[top] if MIN_SZ <= b.get("size", 0) <= MAX_SZ]
        if cand:
            picks.append(sorted(cand, key=lambda x: x["size"])[len(cand) // 2])
    picks = picks[:N_FILES]

    rows = []
    for b in picks:
        name = urllib.parse.quote(b["path"])
        try:
            text = _net.fetch(RAW + name, min_interval=0.5, timeout=120)
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {b['path']}: {exc}")
            continue
        n_chars = len(text)
        n_bytes = len(text.encode("utf-8"))
        n_tok = len(tok.encode(text, add_special_tokens=False).ids)
        punct = sum(1 for ch in text if ch in "，。；：！？、（）《》「」『』·…—")
        tables = text.count("|") + text.count("┌") + text.count("──")
        rows.append({
            "path": b["path"], "size_bytes_on_github": b["size"],
            "chars": n_chars, "bytes": n_bytes,
            "bytes_per_char": round(n_bytes / n_chars, 3),
            "tokens": n_tok, "tokens_per_char": round(n_tok / n_chars, 4),
            "punct_per_char": round(punct / n_chars, 4),
            "table_markers": tables,
        })
        print(f"  {b['path']}: {n_chars} chars, {n_bytes} B, "
              f"{n_tok} tok, {n_tok / n_chars:.3f} tok/char")

    if not rows:
        raise SystemExit("no sample downloaded")
    total_b = sum(r["bytes"] for r in rows)
    total_c = sum(r["chars"] for r in rows)
    total_t = sum(r["tokens"] for r in rows)
    summary = {
        "repo": REPO,
        "files_sampled": len(rows),
        "chars": total_c, "bytes": total_b, "tokens": total_t,
        "bytes_per_char": round(total_b / total_c, 3),
        "tokens_per_char": round(total_t / total_c, 4),
        "punct_per_char": round(sum(r["punct_per_char"] * r["chars"] for r in rows) / total_c, 4),
        "samples": rows,
    }
    print(json.dumps({k: summary[k] for k in
                      ("files_sampled", "bytes_per_char", "tokens_per_char", "punct_per_char")},
                     ensure_ascii=False, indent=1))
    _net.save("daizhige_text.json", summary)


if __name__ == "__main__":
    main()
