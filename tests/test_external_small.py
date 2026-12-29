# -*- coding: utf-8 -*-
import collections
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
D = ROOT / "docs" / "bench" / "external_small"


def _rows(name):
    return [json.loads(l) for l in (D / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def test_cmmlu_150_is_official_stratified_subset():
    rows = _rows("cmmlu_150.jsonl")
    assert len(rows) == 150 and len({r["id"] for r in rows}) == 150
    by = collections.Counter(r["subject"] for r in rows)
    assert len(by) == 67
    assert set(by.values()) == {2, 3}
    assert all(r["answer"] in "ABCD" for r in rows)
    assert all(r["source"].startswith("CMMLU v1.0.1") for r in rows)


def test_ifeval_150_covers_all_official_types():
    rows = _rows("ifeval_150.jsonl")
    assert len(rows) == 150 and len({r["id"] for r in rows}) == 150
    assert len({t for r in rows for t in r["instruction_id_list"]}) == 25
    assert all(r["source"] == "IFEval official 541" for r in rows)


def test_manifest_and_official_evaluator_present():
    m = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
    assert m["cmmlu"]["n"] == 150 and m["ifeval"]["n"] == 150
    assert len(m["ifeval"]["coverage"]) == 25
    assert (ROOT / "ops" / "eval" / "external_ifeval_bbh" / "official_ifeval" / "evaluation_lib.py").is_file()
