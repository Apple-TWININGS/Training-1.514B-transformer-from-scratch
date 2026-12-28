#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V33 DPO stage-3: turn COMET-22 scored candidates into (prompt, chosen, rejected) pairs.

For every source we keep the highest-COMET candidate as `chosen` and the
lowest-COMET candidates as `rejected`, requiring a minimum COMET gap
(default 0.05).  With --pairs-per-prompt 2 we emit (top1, worst) and
(top1, second-worst), giving more pairs from each self-generated group.

Output pair format consumed by ops/train/_dpo.py:
  {"prompt", "chosen", "rejected", ...meta}

Usage:
  python ops/sft/_build_v33_dpo_pairs.py \
    --scores /root/autodl-tmp/quality_new_experts/mt_v33/dpo_comet_scores.jsonl \
    --out /root/autodl-tmp/quality_new_experts/mt_v33/dpo_pairs.jsonl \
    --gap 0.05 --pairs-per-prompt 2
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gap", type=float, default=0.05)
    ap.add_argument("--pairs-per-prompt", type=int, default=2)
    ap.add_argument("--min-chosen", type=float, default=0.0)
    ap.add_argument("--max-chosen", type=float, default=1.0)
    ap.add_argument("--summary", default="")
    a = ap.parse_args(argv)

    rows = []
    with open(a.scores, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    pairs, gaps = [], []
    stat = collections.Counter()
    for r in rows:
        cands = r.get("candidates", [])
        scores = r.get("comet", [])
        if len(cands) < 2 or len(scores) != len(cands):
            stat["no_scores"] += 1
            continue
        order = sorted(range(len(cands)), key=lambda i: -float(scores[i]))
        top = order[0]
        chosen, cs = cands[top], float(scores[top])
        if not (a.min_chosen <= cs <= a.max_chosen):
            stat["chosen_out_of_range"] += 1
            continue
        bottoms = [i for i in reversed(order[1:]) if cands[i] != chosen]
        n = 0
        for bi in bottoms:
            gap = cs - float(scores[bi])
            if gap < a.gap:
                break
            rejected = cands[bi]
            if not rejected or rejected == chosen:
                continue
            pairs.append({
                "prompt": r["prompt"], "chosen": chosen, "rejected": rejected,
                "id": r.get("id"), "direction": r.get("direction"), "src": r.get("src"),
                "comet_chosen": round(cs, 5), "comet_rejected": round(float(scores[bi]), 5),
                "gap": round(gap, 5),
                "body": r.get("body"), "reference": r.get("reference"),
            })
            gaps.append(gap)
            n += 1
            if n >= a.pairs_per_prompt:
                break
        if n == 0:
            stat["gap_too_small"] += 1
        else:
            stat["prompts_with_pair"] += 1

    gaps.sort()
    summary = {
        "sources": len(rows), "pairs": len(pairs), "gap_threshold": a.gap,
        "pairs_per_prompt": a.pairs_per_prompt,
        "gap_p50": gaps[len(gaps) // 2] if gaps else None,
        "gap_p90": gaps[int(len(gaps) * 0.9)] if gaps else None,
        "stat": dict(stat),
    }
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    if a.summary:
        pathlib.Path(a.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
