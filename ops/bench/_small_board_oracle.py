#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Per-question oracle / static per-dimension upper bounds for the 610-v3en board.

This is an analysis script, not an eval: it rejudges existing answer JSONL with
the same judge_v5 used by the official board score.  An oracle router is an
upper bound, not a deployable result.

Usage:
  python ops/bench/_small_board_oracle.py --bench-version v3en \
    --model base=.../base.jsonl --model soup=.../soup.jsonl ...
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import pathlib
import sys


def load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--bench-version", default="v3en")
    ap.add_argument("--judge-dir", default="dist/judge_v5")
    ap.add_argument("--model", action="append", required=True, metavar="NAME=ANSWERS.jsonl")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    repo = pathlib.Path(a.repo).resolve()
    score_mod = load("b610", repo / "ops/eval/_board610_score.py")
    sys.path.insert(0, str(repo / a.judge_dir))
    from judge import judge_code, judge_item

    bench = score_mod.load_bench(repo, a.bench_version)
    names, oks, dims = [], {}, {}
    for spec in a.model:
        name, path_s = spec.split("=", 1)
        names.append(name)
        rows = [json.loads(l) for l in pathlib.Path(path_s).read_text(encoding="utf-8").splitlines() if l.strip()]
        ok, dimof = {}, {}
        for r in rows:
            key = (r["suite"], int(r["qid"]))
            it = bench.get(key)
            if it is None:
                continue
            dim = r.get("dim") or it.get("dim") or "?"
            v = judge_code(it, r["text"]) if dim == "code" else judge_item(it, r["text"])
            ok[key] = 1 if (v.get("ok") if isinstance(v, dict) else bool(v)) else 0
            dimof[key] = dim
        oks[name], dims[name] = ok, dimof
    keys = sorted(oks[names[0]])
    all_dims = sorted(set(dims[names[0]].values()))
    oracle = {k: max(oks[n][k] for n in names) for k in keys}
    unique = collections.defaultdict(collections.Counter)
    for k in keys:
        winners = [n for n in names if oks[n][k]]
        if len(winners) == 1:
            unique[winners[0]][dims[names[0]][k]] += 1
    per_dim = {}
    for d in all_dims:
        ks = [k for k in keys if dims[names[0]][k] == d]
        totals = {n: sum(oks[n][k] for k in ks) for n in names}
        best = max(totals, key=totals.get)
        per_dim[d] = {
            "n": len(ks),
            "soup": totals.get("soup"),
            "best_single": totals[best],
            "best_name": best,
            "oracle_union": sum(1 for k in ks if any(oks[n][k] for n in names)),
            "unique_wins": {n: unique[n][d] for n in names if unique[n][d]},
        }
    res = {
        "bench": a.bench_version,
        "models": names,
        "totals": {n: sum(oks[n].values()) for n in names},
        "oracle_all": sum(oracle.values()),
        "oracle_n": len(keys),
        "static_best_per_dim": sum(v["best_single"] for v in per_dim.values()),
        "per_dim": per_dim,
        "unique_wins": {n: sum(unique[n].values()) for n in names},
        "adds_to_soup": {n: sum(1 for k in keys if oks[n][k] and not oks["soup"][k])
                         for n in names if "soup" in oks},
        "loses_vs_soup": {n: sum(1 for k in keys if oks["soup"][k] and not oks[n][k])
                          for n in names if "soup" in oks},
    }
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
