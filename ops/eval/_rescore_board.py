#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Re-score every archived 610-v2 answer file with a given judge directory.

Writes one JSONL row per arm: {name,total,dims,judge_dir,file}.  Used to compare
the historical judge_v5 ruler against judge_v6 (translation/tool fixes) on
identical answers.  Run on 002 where all `_610v2.jsonl` files live.

  python ops/eval/_rescore_board.py --answers-dir /root/autodl-tmp/eval/board \
      --judge-dir dist/judge_v6 --out /root/autodl-tmp/eval/rescore_v6.jsonl
"""
from __future__ import annotations
import argparse, collections, importlib.util, json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers-dir", required=True)
    ap.add_argument("--judge-dir", default="dist/judge_v5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="extra answer files (e.g. MoE board610.jsonl)")
    ap.add_argument("--pattern", default="*_610v2.jsonl")
    ap.add_argument("--bench-version", choices=["v2", "v3"], default="v2")
    a = ap.parse_args()
    repo = ROOT
    spec = importlib.util.spec_from_file_location("bscore", str(repo / "ops/eval/_board610_score.py"))
    bs = importlib.util.module_from_spec(spec); spec.loader.exec_module(bs)
    bench = bs.load_bench(repo, a.bench_version)
    sys.path.insert(0, str(repo / a.judge_dir))
    from judge import judge_item, judge_code
    files = sorted(pathlib.Path(a.answers_dir).glob(a.pattern)) + [pathlib.Path(x) for x in a.extra]
    out = []
    for fp in files:
        try:
            rows = [json.loads(l) for l in fp.open(encoding="utf-8") if l.strip()]
        except Exception:
            continue
        if len(rows) < 500:
            continue
        dims = collections.Counter(); tot = 0; n = 0
        for r in rows:
            key = (r["suite"], int(r["qid"])); it = bench.get(key)
            if it is None:
                continue
            if (r.get("dim") or it.get("dim")) == "code":
                v = judge_code(it, r["text"])
            else:
                v = judge_item(it, r["text"])
            ok = 1 if (v.get("ok") if isinstance(v, dict) else bool(v)) else 0
            tot += ok; n += 1
            dims[r.get("dim") or it.get("dim") or "?"] += ok
        row = {"name": fp.stem.replace("_610v2", "") if fp.parent.name == "board" else fp.parent.name + ":" + fp.stem,
               "file": str(fp), "judge_dir": a.judge_dir, "n": n, "total": tot,
               "dims": dict(sorted(dims.items()))}
        out.append(row)
        print(f"{row['name']:42s} {tot:4d}/{n}", flush=True)
    pathlib.Path(a.out).write_text(chr(10).join(json.dumps(r, ensure_ascii=False) for r in out) + chr(10), encoding="utf-8")
    print(f"[wrote] {a.out} arms={len(out)}")


if __name__ == "__main__":
    raise SystemExit(main())
