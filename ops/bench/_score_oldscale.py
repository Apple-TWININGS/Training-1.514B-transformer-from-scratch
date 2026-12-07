# -*- coding: utf-8 -*-
"""Old-scale (delivered 305 ruler): raw check rule + DeepSeek semantic rejudge of rule-fail items.

This reproduces the ruler used for the external models in board_merged.json:
  semantic = raw `check` pass + DeepSeek (lenient SYS) passes on check-fail items.
Usage:
  DEEPSEEK_API_KEY=... python ops/bench/_score_oldscale.py --answers .cache/suite_t2r.jsonl --name t2r_oldscale --json .cache/oldscale_t2r.json
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ops" / "bench"))
import _rejudge_deepseek as R  # noqa: E402

SUITES = {
    "v3": REPO / "docs/bench/bench300-v3-1123.json",
    "tool": REPO / "dist/20261122/bench/tool_125.json",
    "supp": REPO / "dist/20261122/bench/supp_200.json",
}
CACHE = REPO / ".cache"


def raw_ok(ans: str, chk: dict) -> bool:
    a = ans or ""
    if chk.get("len_max") and len(a) > int(chk["len_max"]):
        return False
    if chk.get("len_min") and len(a) < int(chk["len_min"]):
        return False
    for g in chk.get("all", []):
        kws = g if isinstance(g, list) else [g]
        if not any(str(k).lower() in a.lower() for k in kws):
            return False
    for g in chk.get("any", []):
        kws = g if isinstance(g, list) else [g]
        if not any(str(k).lower() in a.lower() for k in kws):
            return False
    return True


def load_bench():
    out = {}
    for suite, p in SUITES.items():
        if not p.is_file():
            print("[warn] missing", p, flush=True)
            continue
        for it in json.loads(p.read_text(encoding="utf-8")):
            out[(suite, int(it["id"]))] = it
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=20)
    a = ap.parse_args()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("missing DEEPSEEK_API_KEY")
        return 1
    bench = load_bench()
    rows = []
    for line in open(a.answers, encoding="utf-8"):
        r = json.loads(line)
        it = bench.get((str(r.get("suite")), int(r.get("qid", -1))))
        if not it:
            continue
        rows.append({"suite": r["suite"], "qid": int(r["qid"]), "dim": it.get("dim"),
                     "q": it.get("q"), "check": it.get("check") or {},
                     "spec": R.spec_text(it), "text": r.get("text") or "",
                     "raw_ok": raw_ok(r.get("text") or "", it.get("check") or {})})
    fails = [r for r in rows if not r["raw_ok"]]
    print(f"{a.name}: n={len(rows)} raw_rule={len(rows)-len(fails)} fails={len(fails)}", flush=True)
    items = [{"id": i + 1, "q": (r["q"] or "")[:300], "req": r["spec"], "a": (r["text"] or "")[:1200]}
             for i, r in enumerate(fails)]
    got = {}
    batches = [items[i:i + a.batch] for i in range(0, len(items), a.batch)]

    def work(b):
        return R.call_ds(b)

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, res in enumerate(ex.map(work, batches), 1):
            got.update(res)
            if k % 5 == 0 or k == len(batches):
                print(f"  {len(got)}/{len(items)}", flush=True)
    sem = len(rows) - len(fails)
    by_dim = collections.defaultdict(lambda: [0, 0, 0])  # rule, sem, n
    for r in rows:
        d = r["dim"] or "?"
        by_dim[d][2] += 1
        by_dim[d][0] += int(r["raw_ok"])
    for i, r in enumerate(fails):
        v = got.get(i + 1)
        new = bool(v and v[0])
        if new:
            sem += 1
        by_dim[r["dim"] or "?"][1] += int(r["raw_ok"] or new)
    # fill sem for non-fails
    for r in rows:
        if r["raw_ok"]:
            by_dim[r["dim"] or "?"][1] += 1
    # note: sem part for fails added above; non-fails added here
    out = {"name": a.name, "n": len(rows), "rule": len(rows) - len(fails), "semantic": sem,
           "dims": {k: {"rule": v[0], "sem": v[1], "n": v[2]} for k, v in sorted(by_dim.items())}}
    print(json.dumps({"name": a.name, "rule": out["rule"], "semantic": out["semantic"],
                      "n": out["n"]}, ensure_ascii=False), flush=True)
    print("dims:", json.dumps(out["dims"], ensure_ascii=False), flush=True)
    if a.json:
        p = pathlib.Path(a.json) if a.json.startswith("/") else CACHE / a.json
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("saved", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
