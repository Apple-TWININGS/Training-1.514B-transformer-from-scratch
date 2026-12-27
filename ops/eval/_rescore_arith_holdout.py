# -*- coding: utf-8 -*-
"""Rescore saved arithmetic-holdout outputs with the current extractor.

Reads a JSON produced by ``_eval_arith_holdout.py`` (records keep ``raw`` and
``gold``), recomputes ``got`` / ``ok`` / total / ``by_kind`` using
``_arith_extract.extract_answer`` and writes ``<input>.rescored.json``.
The legacy score is kept under ``legacy_ok`` for transparency.

Usage:
    python ops/eval/_rescore_arith_holdout.py --json a.json b.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _arith_extract import extract_answer, same_number  # noqa: E402


def rescore(path: pathlib.Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    recs = d.get("records", [])
    by_kind: dict[str, list[int]] = {}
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
        kind = str(rec.get("kind", "?"))
        by_kind.setdefault(kind, [0, 0])
        by_kind[kind][0] += int(good)
        by_kind[kind][1] += 1
    out = dict(d)
    out["legacy_ok"] = d.get("ok", 0)
    out["ok"] = ok
    out["n"] = len(recs)
    out["rate"] = ok / max(1, len(recs))
    out["by_kind"] = {
        k: {"ok": v[0], "n": v[1], "rate": v[0] / max(1, v[1])}
        for k, v in sorted(by_kind.items())
    }
    out["extractor"] = "conclusion-marker-then-last-number"
    out_path = path.with_suffix(path.suffix + ".rescored.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{path.name}: legacy {d.get('ok', 0)}/{len(recs)} -> rescored {ok}/{len(recs)}"
          f" = {ok / max(1, len(recs)) * 100:.1f}% -> {out_path}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", nargs="+", required=True)
    a = ap.parse_args()
    for p in a.json:
        rescore(pathlib.Path(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
