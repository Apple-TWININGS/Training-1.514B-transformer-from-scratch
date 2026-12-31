# -*- coding: utf-8 -*-
"""Independently verify the local V16 C-Eval result jsonl against the raw parquet data."""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "metrics" / "ceval_v16_20261221"
DATA = OUT / "ceval-exam"


def main() -> int:
    manifest = json.loads((OUT / "data_manifest.json").read_text(encoding="utf-8"))
    subs = sorted(manifest["subjects"])
    assert len(subs) == 52
    for tag in ("0shot", "5shot"):
        jp = OUT / f"v16_ceval_val_{tag}.jsonl"
        sp = OUT / f"v16_ceval_val_{tag}.json"
        if not jp.exists():
            print(f"[skip] {tag}: missing")
            continue
        rows = [json.loads(l) for l in jp.read_text(encoding="utf-8").splitlines() if l]
        s = json.loads(sp.read_text(encoding="utf-8"))
        assert len(rows) == 1346 == s["n_items"], len(rows)
        bys = {}
        for r in rows:
            bys.setdefault(r["subject"], []).append(r)
        assert sorted(bys) == subs, (len(bys), set(subs) - set(bys))
        for subj in subs:
            val = pd.read_parquet(DATA / subj / "val-00000-of-00001.parquet")
            expect_ids = sorted(int(x) for x in val["id"].tolist())
            got_ids = sorted(int(r["id"]) for r in bys[subj])
            assert got_ids == expect_ids, (subj, len(got_ids), len(expect_ids))
            gold_map = {int(x["id"]): str(x["answer"]).strip().upper() for _, x in val.iterrows()}
            for r in bys[subj]:
                assert r["gold"] == gold_map[int(r["id"])], (subj, r["id"], r["gold"], gold_map[int(r["id"])])
                assert r["pred"] in ("A", "B", "C", "D"), (subj, r["id"], r["pred"])
                assert r["ok"] == (r["pred"] == r["gold"]), (subj, r["id"])
        ok = sum(r["ok"] for r in rows)
        assert ok == s["n_ok"], (ok, s["n_ok"])
        assert abs(ok / len(rows) - s["micro_acc"]) < 1e-12
        assert s["limit_per_subject"] is None
        assert s["shots"] == (0 if tag == "0shot" else 5)
        print(f"[ok] {tag}: {ok}/{len(rows)} = {100*ok/len(rows):.2f}% · 52 subjects · all ids/gold/ok match raw parquet · no limit")
    print("VERIFY PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
