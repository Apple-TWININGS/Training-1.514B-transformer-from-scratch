#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare two _judge_story.py JSON files on paired items."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib


def load(p):
    d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    items = [r for r in d["items"] if r.get("score")]
    by_id = {r["id"]: r for r in items}
    return by_id, items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--label-base", default="base")
    ap.add_argument("--label-cand", default="cand")
    a = ap.parse_args()
    b, bi = load(a.base)
    c, ci = load(a.cand)
    ids = sorted(set(b) & set(c))
    if not ids:
        # Board-derived creative30 files use 610 qids, not short:0..29; pair by prompt.
        bp = {r["prompt"].strip(): r for r in bi}
        cp = {r["prompt"].strip(): r for r in ci}
        keys = sorted(set(bp) & set(cp))
        b = {k: bp[k] for k in keys}
        c = {k: cp[k] for k in keys}
        ids = keys
    print(f"paired items: {len(ids)}")
    for k in ("fluency", "story", "instruction", "overall"):
        mb = sum(b[i]["score"][k] for i in ids) / len(ids)
        mc = sum(c[i]["score"][k] for i in ids) / len(ids)
        wins = sum(1 for i in ids if c[i]["score"][k] > b[i]["score"][k])
        ties = sum(1 for i in ids if c[i]["score"][k] == b[i]["score"][k])
        losses = len(ids) - wins - ties
        print(f"{k:11s} {a.label_base}={mb:.3f} {a.label_cand}={mc:.3f} "
              f"delta={mc-mb:+.3f}  W/T/L={wins}/{ties}/{losses}")
    by = collections.defaultdict(list)
    for i in ids:
        kind = b[i]["kind"]
        by[kind].append(i)
    print("-- by kind (overall) --")
    for kind, ii in sorted(by.items()):
        mb = sum(b[i]["score"]["overall"] for i in ii) / len(ii)
        mc = sum(c[i]["score"]["overall"] for i in ii) / len(ii)
        print(f"{kind:20s} n={len(ii):2d} {a.label_base}={mb:.2f} {a.label_cand}={mc:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
