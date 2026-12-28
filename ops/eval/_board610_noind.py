# -*- coding: utf-8 -*-
"""Score 610-v2 answers with and without the 6 legacy Indonesian translation items.

The official 610-v2 translation dim has 37 items: 12 zh->en, 19 en->zh and
6 zh->id (supp ids 2191-2195, 2198, inherited from supp_200).  Indonesian is
not a V31/V32 training target, so for those arms we report both the official
610-v2 and the 604-item board / 31-item translation dim with Indonesian
excluded.  Old arms with stored answers can be re-scored the same way.

Usage:
    python ops/eval/_board610_noind.py --answers <answers.jsonl> --repo . --bench-version v2
    # add --json to print machine-readable JSON
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import pathlib
import sys

ID_IDS = {("supp", 2191), ("supp", 2192), ("supp", 2193), ("supp", 2194), ("supp", 2195), ("supp", 2198)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--bench-version", default="v2")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    repo = pathlib.Path(a.repo).resolve()
    sys.path.insert(0, str(repo / "ops/eval"))
    sys.path.insert(0, str(repo / "dist/judge_v5"))
    from _board610_score import load_bench  # noqa: E402
    from judge import judge_code, judge_item  # noqa: E402
    bench = load_bench(repo, a.bench_version)
    rows = [json.loads(l) for l in pathlib.Path(a.answers).open(encoding="utf-8") if l.strip()]
    total = 0
    total_noid = 0
    n = 0
    n_noid = 0
    by_dim = collections.defaultdict(lambda: [0, 0])
    by_dim_noid = collections.defaultdict(lambda: [0, 0])
    ind_ok = 0
    for r in rows:
        key = (r["suite"], int(r["qid"]))
        it = bench.get(key)
        if it is None:
            continue
        v = judge_code(it, r["text"]) if it.get("dim") == "code" else judge_item(it, r["text"])
        ok = 1 if v.get("ok") else 0
        d = r.get("dim") or it.get("dim") or "?"
        total += ok
        n += 1
        by_dim[d][0] += ok
        by_dim[d][1] += 1
        if key in ID_IDS:
            ind_ok += ok
            continue
        total_noid += ok
        n_noid += 1
        by_dim_noid[d][0] += ok
        by_dim_noid[d][1] += 1
    out = {
        "name": pathlib.Path(a.answers).stem,
        "official": {"ok": total, "n": n, "pct": round(100.0 * total / max(1, n), 1)},
        "no_indonesian": {"ok": total_noid, "n": n_noid, "pct": round(100.0 * total_noid / max(1, n_noid), 1)},
        "indonesian_items": {"ok": ind_ok, "n": len(ID_IDS)},
        "translation": {"official": by_dim["translation"], "no_indonesian": by_dim_noid["translation"]},
        "dims_no_indonesian": {k: {"ok": v[0], "n": v[1]} for k, v in sorted(by_dim_noid.items())},
    }
    if a.json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        print(f"{out['name']}: official {total}/{n} ({out['official']['pct']}%) | no-Indonesian {total_noid}/{n_noid} "
              f"({out['no_indonesian']['pct']}%) | zh->id items {ind_ok}/{len(ID_IDS)} | "
              f"translation {by_dim['translation'][0]}/{by_dim['translation'][1]} -> "
              f"{by_dim_noid['translation'][0]}/{by_dim_noid['translation'][1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
