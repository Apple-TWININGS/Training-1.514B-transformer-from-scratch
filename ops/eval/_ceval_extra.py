# -*- coding: utf-8 -*-
"""Extra statistics for the report: bias-adjusted baseline, Wilson CI, samples, subject table."""
from __future__ import annotations

import collections
import json
import math
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "metrics" / "ceval_v16_20261221"
DATA = OUT / "ceval-exam"
sys.path.insert(0, str(ROOT / "ops" / "eval"))
import _ceval_lib as L  # noqa: E402


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - hw, c + hw


def main():
    tags = [t for t in ("0shot", "5shot") if (OUT / f"v16_ceval_val_{t}.json").exists()]
    for tag in tags:
        s = json.loads((OUT / f"v16_ceval_val_{tag}.json").read_text(encoding="utf-8"))
        rows = [json.loads(l) for l in (OUT / f"v16_ceval_val_{tag}.jsonl").read_text(encoding="utf-8").splitlines() if l]
        n, k = s["n_items"], s["n_ok"]
        lo, hi = wilson(k, n)
        print(f"\n===== {tag}: {k}/{n} = {100*k/n:.2f}%  Wilson95 [ {100*lo:.2f}%, {100*hi:.2f}% ] =====")
        # subject-wise label-shuffle expectation (keep per-subject prediction & gold marginals)
        bys = collections.defaultdict(list)
        for r in rows:
            bys[r["subject"]].append(r)
        exp_ok = 0.0
        exp0_ok = 0.0  # always-A baseline within subject
        for subj, rs in bys.items():
            npred = collections.Counter(r["pred"] for r in rs)
            ngold = collections.Counter(r["gold"] for r in rs)
            ns = len(rs)
            exp_ok += sum(npred[c] * ngold[c] for c in "ABCD") / ns
            exp0_ok += ngold["A"]
        print(f"per-subject label-shuffle expectation (bias kept): {exp_ok:.1f}/{n} = {100*exp_ok/n:.2f}%")
        print(f"always-A baseline: {exp0_ok}/{n} = {100*exp0_ok/n:.2f}%")
        # accuracy by category & subject per gold dist
        cats = s["categories"]
        print("category micro/macro:",
              {c: (round(100*d["micro_acc"], 2), round(100*d["macro_acc"], 2), d["ok"], d["n"], d["n_subjects"]) for c, d in cats.items()})
        # samples: 2 correct + 2 wrong (prefer short, readable items)
        print("samples:")
        want = [("correct", "art_studies"), ("correct", "logic"),
                ("wrong", "high_school_chinese"), ("wrong", "computer_network"),
                ("wrong", "middle_school_biology")]
        cache = {}
        for kind, subj in want:
            okflag = kind == "correct"
            cand = [r for r in rows if r["subject"] == subj and r["ok"] == okflag]
            if not cand:
                continue
            r = cand[0]
            if subj not in cache:
                cache[subj] = pd.read_parquet(DATA / subj / "val-00000-of-00001.parquet")
            df = cache[subj]
            row = df[df["id"] == r["id"]].iloc[0].to_dict()
            print(f"- [{kind}] {subj} id={r['id']} gold={r['gold']} pred={r['pred']} raw={r['raw']!r}")
            print(f"  Q: {row['question']}")
            for c in "ABCD":
                print(f"  {c}. {row[c]}")
            print(f"  explanation: {str(row.get('explanation',''))[:200]}")


if __name__ == "__main__":
    main()
