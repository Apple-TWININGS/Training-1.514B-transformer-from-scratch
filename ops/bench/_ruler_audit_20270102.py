#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Per-item 610-v3 / 610-v3en rule audit for the 14 semantic arms.

Run once per judge directory (judge implementations share top-level module
names, so they must be loaded in separate processes):

  python ops/bench/_ruler_audit_20270102.py --judge-dir dist/judge_v5 \
      --bench-version v3 --out .cache/ruler_audit_20270102/v5_v3.json
  python ops/bench/_ruler_audit_20270102.py --judge-dir dist/judge_v5_strict \
      --bench-version v3 --out .cache/ruler_audit_20270102/strict_v3.json

Outputs per-arm totals/dims plus per-item ok/why so echo false negatives and
v5-vs-strict disagreements can be enumerated exactly.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-dir", default="dist/judge_v5")
    ap.add_argument("--bench-version", default="v3", choices=["v3", "v3en"])
    ap.add_argument("--answers-dir", default=".cache/new_expert_work/semantic/answers_v3")
    ap.add_argument("--arms", default="", help="comma-separated arm prefixes; default = all *_610v3.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    repo = ROOT
    sys.path.insert(0, str(repo / a.judge_dir))
    sys.path.insert(0, str(repo / "ops/eval"))
    from judge import judge_code, judge_item  # noqa: PLC0415
    from _board610_score import load_bench  # noqa: PLC0415

    bench = load_bench(repo, a.bench_version)
    ans_dir = repo / a.answers_dir
    files = sorted(ans_dir.glob("*_610v3.jsonl"))
    if a.arms:
        wanted = {x.strip() for x in a.arms.split(",") if x.strip()}
        files = [f for f in files if any(f.name.startswith(w) for w in wanted)]

    out = {"judge_dir": a.judge_dir, "bench_version": a.bench_version, "arms": {}}
    for f in files:
        arm = f.name[:-len("_610v3.jsonl")]
        rows = [json.loads(l) for l in f.open(encoding="utf-8") if l.strip()]
        dims = collections.defaultdict(lambda: [0, 0])
        items = {}
        echo = []
        for r in rows:
            key = (r["suite"], int(r["qid"]))
            it = bench.get(key)
            if it is None:
                print("MISSING", arm, key, file=sys.stderr)
                continue
            if (r.get("dim") or it.get("dim")) == "code":
                v = judge_code(it, r["text"])
            else:
                v = judge_item(it, r["text"])
            ok = 1 if v.get("ok") else 0
            why = v.get("why", "")
            dim = r.get("dim") or it.get("dim") or "?"
            dims[dim][0] += ok
            dims[dim][1] += 1
            items[f"{r['suite']}:{r['qid']}"] = [ok, why]
            if why == "回声（抄题面）":
                echo.append({"key": f"{r['suite']}:{r['qid']}", "dim": dim,
                             "q": it.get("q"), "want": it.get("want"), "answer": r["text"]})
        total = sum(x[0] for x in dims.values())
        n = sum(x[1] for x in dims.values())
        out["arms"][arm] = {"total": total, "n": n,
                            "dims": {k: {"ok": v[0], "n": v[1]} for k, v in sorted(dims.items())},
                            "echo_count": len(echo), "echo": echo, "items": items}
        print(f"{arm:34s} total={total} n={n} echo={len(echo)}", flush=True)
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
