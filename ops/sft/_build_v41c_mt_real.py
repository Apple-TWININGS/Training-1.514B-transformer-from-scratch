#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build V41c translation domain: REAL translation only.

V41b (WMT23 COMET 0.7248) was still 70% `english_v31` synthetic translation
(60,168 of 85,708 rows).  DPO2 (0.7385) is the strongest translation arm and
differs from V41b mainly on zh2en (0.7134 vs 0.6894).  V41c therefore keeps
only the real translation rows -- `translation_v33` (25,217) and the small
`translation` bucket (323) -- and drops english_v31 entirely plus any answer
shorter than 5 characters / duplicate prompts.  Same fields as the V41b
domain so the same `_build_v33_mix.py` (72:28 domain:replay) works.

Usage:
  python ops/sft/_build_v41c_mt_real.py \
    --out /root/autodl-tmp/quality_new_experts/v41/v41c_mt_real_domain.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re

SRC = pathlib.Path("/root/autodl-tmp/quality_new_experts/v41/v41b_mt_pure_domain.jsonl")
KEEP = {"translation_v33", "translation"}


def clean(s: str) -> str:
    return (s.replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
            .replace("\x0b", "\n").replace("\x0c", "\n")
            .replace("\x1c", "\n").replace("\x1d", "\n").replace("\x1e", "\n"))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(
        pathlib.Path("/root/autodl-tmp/quality_new_experts/v41/v41c_mt_real_domain.jsonl")))
    ap.add_argument("--summary", default="")
    a = ap.parse_args()
    src = pathlib.Path(a.src)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    kept = []
    drop = collections.Counter()
    per = collections.Counter()
    for line in src.open(encoding="utf-8"):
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
    st = {"src": str(src), "out": str(out), "rows": len(kept), "per_tag": dict(per),
          "drops": dict(drop)}
    summary = pathlib.Path(a.summary) if a.summary else out.with_suffix(".summary.json")
    summary.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
