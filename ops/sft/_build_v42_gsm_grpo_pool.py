#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the GSM8K-English-train prompt pool for V42 GRPO.

Only the official GSM8K train split is used (gold after ``####``).  The pool is
shuffled once and saved with resume-independent ids; a probe can score a prefix
to find prompts with mixed pass@G, which avoids updating on zero-variance groups
after the SFT arm has already seen the train set.
"""
from __future__ import annotations

import json
import pathlib
import random
import re
import sys
from collections import Counter

G = pathlib.Path("/root/autodl-tmp/quality_new_experts/reasoning/gsm8k_en_train.gated.jsonl")
EVAL_FILES = [
    pathlib.Path("/root/repo/docs/bench/external_small/gsm8k_100.jsonl"),
    pathlib.Path("/root/repo/docs/bench/external_full/gsm8k_1319.jsonl"),
]
OUT = pathlib.Path("/root/autodl-tmp/quality_new_experts/v42/v42_gsm_en_train_pool.jsonl")
SUMMARY = OUT.with_suffix(".summary.json")


def clean(s: str) -> str:
    return (str(s).replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
            .replace("\x0b", "\n").replace("\x0c", "\n")
            .replace("\x1c", "\n").replace("\x1d", "\n").replace("\x1e", "\n"))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", clean(s)).strip().lower()


def gold_of(a: str) -> float | None:
    m = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", clean(a).split("####")[-1].replace(",", ""))
    return float(m.group()) if m else None


def main() -> int:
    rows = [json.loads(l) for l in G.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_q = set()
    for p in EVAL_FILES:
        for l in p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                eval_q.add(norm(json.loads(l)["question"]))

    pool, seen, drops = [], set(), Counter()
    for i, r in enumerate(rows):
        q = clean(r.get("prompt") or r.get("question") or "").strip()
        a = clean(r.get("answer") or r.get("solution") or "").strip()
        g = gold_of(a)
        n = norm(q)
        if not q or not a or g is None:
            drops["bad_row"] += 1
            continue
        if n in seen:
            drops["dup_prompt"] += 1
            continue
        seen.add(n)
        if n in eval_q:
            drops["eval_exact"] += 1
            continue
        pool.append({"id": i, "q": q, "a": a, "gold": g, "tag": "gsm8k_train",
                     "prompt_preview": q[:80]})
    random.Random(20261230).shuffle(pool)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pool) + "\n", encoding="utf-8")
    st = {"out": str(OUT), "source": str(G), "rows": len(pool),
          "eval_exact_overlap": 0, "eval_prompts": len(eval_q), "drops": dict(drops),
          "shuffle_seed": 20261230,
          "gold_examples": [r["gold"] for r in pool[:10]]}
    SUMMARY.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
