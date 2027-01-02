#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compute the unified semantic score (hybrid historical, the 300+ protocol).

Protocol (matching the historical 610-v1/v3 semantic numbers):
  * rule judge_v5.6+patch+key1123b pass -> keep 1
  * rule fail -> historical 2026-11-26 rubric re-judge (0/1); 1 if it passes
This is the "hybrid historical" score.  The independent strict 0/1 re-judge is
reported as a quality lower bound; the independent historical all-item rejudge
is reported as a secondary check.

Usage:
  python ops/bench/_hybrid_semantic_eval.py --answers ... --name cptv3_soup_v28_replace \
      --hist <hist.jsonl> [--strict <strict.jsonl>] --out <out.json>
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dist/judge_v5"))
sys.path.insert(0, str(ROOT / "ops/eval"))
from judge import judge_code, judge_item  # noqa: PLC0415
from _board610_score import load_bench  # noqa: PLC0415


def load_verdicts(path: pathlib.Path) -> dict[str, int]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = f"{r['suite']}:{r['qid']}"
        v = r.get("v", r.get("ok", r.get("correct")))
        out[key] = 1 if v in (1, True, "1") else 0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--hist", required=True)
    ap.add_argument("--strict", default="")
    ap.add_argument("--bench-version", default="v3en")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    repo = ROOT
    bench = load_bench(repo, a.bench_version)
    rows = [json.loads(l) for l in pathlib.Path(a.answers).open(encoding="utf-8") if l.strip()]
    hist = load_verdicts(pathlib.Path(a.hist))
    strict = load_verdicts(pathlib.Path(a.strict)) if a.strict else {}
    dims = collections.defaultdict(lambda: collections.Counter())
    n = 0
    miss_hist = []
    rule_total = hyb_h_total = ind_h_total = hyb_s_total = ind_s_total = 0
    keys = set()
    for r in rows:
        key = (r["suite"], int(r["qid"]))
        it = bench.get(key)
        if it is None:
            continue
        k = f"{r['suite']}:{r['qid']}"
        if k in keys:
            raise SystemExit(f"duplicate key {k}")
        keys.add(k)
        if (r.get("dim") or it.get("dim")) == "code":
            v = judge_code(it, r["text"])
        else:
            v = judge_item(it, r["text"])
        rule = 1 if v.get("ok") else 0
        hv = hist.get(k)
        if hv is None:
            miss_hist.append(k)
            hv = 0
        sv = strict.get(k, 0)
        n += 1
        rule_total += rule
        ind_h_total += hv
        hyb_h = rule if rule else hv
        hyb_h_total += hyb_h
        hyb_s = rule if rule else sv
        hyb_s_total += hyb_s
        ind_s_total += sv
        dim = r.get("dim") or it.get("dim") or "?"
        dims[dim]["n"] += 1
        dims[dim]["rule"] += rule
        dims[dim]["hybrid_hist"] += hyb_h
        dims[dim]["independent_hist"] += hv
        dims[dim]["hybrid_strict"] += hyb_s
        dims[dim]["independent_strict"] += sv
    out = {
        "name": a.name, "bench_version": a.bench_version, "n": n,
        "rule": rule_total,
        "hybrid_hist": hyb_h_total,
        "independent_hist": ind_h_total,
        "hybrid_strict": hyb_s_total if strict else None,
        "independent_strict": ind_s_total if strict else None,
        "dims": {k: dict(v) for k, v in sorted(dims.items())},
        "missing_hist": miss_hist[:20], "missing_hist_count": len(miss_hist),
    }
    print(json.dumps(out, ensure_ascii=False))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
