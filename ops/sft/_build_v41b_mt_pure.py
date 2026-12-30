#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the V41b translation-only domain (no English MCQ/vocab/QA).

V41 mt failed on WMT23 (COMET 0.6771, 24/200 empty) and the audit pointed to
raw-base init + a large one-letter MCQ block (english_syn) + only 9.8% real
translation answer tokens.  V39 then showed that mixing English into a
translation expert also hurts.  V41b therefore:
  * keeps only real translation (translation_v33 + the small `translation`
    bucket) and V31 synthetic zh<->en business/contract/tech translation;
  * drops english_syn, english_vocab, english_grammar, english_qa and the
    English patch;
  * drops any answer shorter than 5 characters.
The mix is built with _build_v33_mix.py (28% SFT-10.2 replay, eval screening).

Usage:
  python ops/sft/_build_v41b_mt_pure.py \
    --out /root/autodl-tmp/quality_new_experts/v41/v41b_mt_pure_domain.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re

SRC = pathlib.Path("/root/autodl-tmp/quality_new_experts/v41/v41_mt_en_clean_domain.jsonl")
KEEP = {"translation_v33", "translation", "english_v31"}


def clean(s: str) -> str:
    return (s.replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
            .replace("\x0b", "\n").replace("\x0c", "\n")
            .replace("\x1c", "\n").replace("\x1d", "\n").replace("\x1e", "\n"))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(
        pathlib.Path("/root/autodl-tmp/quality_new_experts/v41/v41b_mt_pure_domain.jsonl")))
    ap.add_argument("--summary", default="")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    kept = []
    drop = collections.Counter()
    per = collections.Counter()
    for line in SRC.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        tag = str(r.get("tag", ""))
        if tag not in KEEP:
            drop["tag_" + tag] += 1
            continue
        q = clean(str(r.get("prompt", "")))
        ans = clean(str(r.get("answer", "")))
        if not q.strip() or not ans.strip():
            drop["empty"] += 1
            continue
        if len(ans.strip()) < 5:
            drop["answer_lt5"] += 1
            continue
        if "印尼" in q or "印尼" in ans:
            drop["indonesian"] += 1
            continue
        k = norm(q)
        if k in seen:
            drop["dup_prompt"] += 1
            continue
        seen.add(k)
        kept.append({"prompt": q, "answer": ans, "tag": tag,
                     "source_bucket": r.get("source_bucket", tag)})
        per[tag] += 1
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n",
                   encoding="utf-8")
    st = {"out": str(out), "rows": len(kept), "per_tag": dict(per),
          "drops": dict(drop)}
    summary = pathlib.Path(a.summary) if a.summary else out.with_suffix(".summary.json")
    summary.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
