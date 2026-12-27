# -*- coding: utf-8 -*-
"""Rescore saved GSM8K-CN outputs with the improved answer extractor.

Same idea as ``_rescore_arith_holdout.py``: records keep ``raw`` and ``gold``.
The old evaluator took the first number when the output had no "答案" marker,
which mis-read intermediate steps as the final answer.
Writes ``<input>.rescored.json``.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _arith_extract import extract_answer, same_number  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", nargs="+", required=True)
    a = ap.parse_args()
    for p in a.json:
        path = pathlib.Path(p)
        d = json.loads(path.read_text(encoding="utf-8"))
        recs = d.get("records", [])
        ok = 0
        for rec in recs:
            got = extract_answer(rec.get("raw", ""))
            gold = str(rec.get("gold", ""))
            good = bool(got) and same_number(got, gold)
            rec["legacy_got"] = rec.get("got", "")
            rec["got"] = got
            rec["legacy_ok"] = rec.get("ok", False)
            rec["ok"] = good
            ok += int(good)
        out = dict(d)
        out["legacy_ok"] = d.get("ok", 0)
        out["ok"] = ok
        out["n"] = len(recs)
        out["rate"] = ok / max(1, len(recs))
        out["extractor"] = "answer-marker-then-conclusion-then-last-number"
        out_path = path.with_suffix(path.suffix + ".rescored.json")
        out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"{path.name}: legacy {d.get('ok', 0)}/{len(recs)} -> rescored {ok}/{len(recs)}"
              f" = {ok / max(1, len(recs)) * 100:.1f}% -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
