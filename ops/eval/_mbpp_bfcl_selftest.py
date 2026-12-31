# -*- coding: utf-8 -*-
"""Self-test for _mbpp_bfcl_scoring (no torch, runs locally).

1) MBPP: every gold solution in sanitized-mbpp.json must pass its own tests.
2) BFCL: every official possible_answer (400) must pass the ported v3 simple
   checker; 6 negative controls must be rejected; string/float normalizations
   must behave like the official checker.

Usage: python ops/eval/_mbpp_bfcl_selftest.py [--data-dir .cache/external_mbpp_bfcl/data]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _mbpp_bfcl_scoring as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".cache/external_mbpp_bfcl/data")
    ap.add_argument("--skip-mbpp-exec", action="store_true")
    a = ap.parse_args()

    mb = json.load(open(os.path.join(a.data_dir, "sanitized-mbpp.json"), encoding="utf-8"))
    print(f"MBPP sanitized n={len(mb)} keys={sorted(mb[0].keys())}")
    if not a.skip_mbpp_exec:
        t0 = time.time()
        bad = []
        for x in mb:
            r = S.run_mbpp_case(x["code"], x["test_imports"], x["test_list"], timeout=10)
            if not r["passed"]:
                bad.append((x["task_id"], r["error_type"]))
        print(f"MBPP gold execution: {len(mb) - len(bad)}/{len(mb)} passed in {time.time() - t0:.1f}s")
        if bad:
            print("  gold failures:", bad[:20])

    bf = [json.loads(l) for l in open(os.path.join(a.data_dir, "BFCL_v3_simple.json"),
                                      encoding="utf-8") if l.strip()]
    gt = [json.loads(l) for l in open(os.path.join(
        a.data_dir, "possible_answer_BFCL_v3_simple.json"), encoding="utf-8") if l.strip()]
    assert len(bf) == len(gt) == 400 and all(x["id"] == y["id"] for x, y in zip(bf, gt))
    ok = strict = 0
    fails = []
    for it, g in zip(bf, gt):
        call = S.gold_call_from_gt(it, g)
        raw = json.dumps({"tool": list(call.keys())[0], "args": call[list(call.keys())[0]]},
                         ensure_ascii=False)
        rec = S.score_bfcl_item(it, g, raw)
        ok += rec["ok"]
        strict += rec["strict_exact"]
        if not rec["ok"]:
            fails.append((it["id"], rec["error_type"], rec["error"][:160]))
    print(f"BFCL gold: {ok}/{len(bf)} accepted, strict_exact {strict}/{len(bf)}")
    for f in fails[:10]:
        print("  FAIL", f)

    # negative controls on simple_0
    it, g = bf[0], gt[0]
    negs = {
        "wrong name": '{"tool": "x", "args": {"base": 10, "height": 5}}',
        "wrong value": '{"tool": "calculate_triangle_area", "args": {"base": 9, "height": 5}}',
        "missing required": '{"tool": "calculate_triangle_area", "args": {"base": 10}}',
        "wrong type": '{"tool": "calculate_triangle_area", "args": {"base": "ten", "height": 5}}',
        "unexpected param": '{"tool": "calculate_triangle_area", "args": {"base": 10, "height": 5, "foo": 1}}',
        "prose only": "The area is 25 square units.",
    }
    for name, raw in negs.items():
        rec = S.score_bfcl_item(it, g, raw)
        print(f"BFCL neg [{name}] ok={rec['ok']} error_type={rec['error_type']}")
    # official-style normalisation: float param accepts int -> float, string
    # params are case/space/punctuation-insensitive
    for it, g in zip(bf, gt):
        if it["id"] == "simple_399":
            raw = json.dumps({"tool": "restaurant_search", "args": {
                "location": "new york city, ny", "cuisine": "ITALIAN", "rating": 4,
                "accepts_credit_cards": True}}, ensure_ascii=False)
            rec = S.score_bfcl_item(it, g, raw)
            print(f"BFCL normalisation simple_399 (lowercase / alias): ok={rec['ok']} "
                  f"strict={rec['strict_exact']}")


if __name__ == "__main__":
    main()
