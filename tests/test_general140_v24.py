# -*- coding: utf-8 -*-
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dist" / "judge_v5"))
from judge import judge_item  # noqa: E402

sys.path.insert(0, str(ROOT / "ops" / "eval"))
from _board610_score import load_bench  # noqa: E402


def _rows():
    return [json.loads(l) for l in (ROOT / "docs/bench/general140_v24.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def test_general140_reference_answers_pass():
    rows = _rows()
    assert len(rows) == 140
    assert len({r["id"] for r in rows}) == 140
    bad = [(r["id"], judge_item(r, r["want"])) for r in rows if not judge_item(r, r["want"]).get("ok")]
    assert not bad, bad[:5]


def test_general140_empty_answers_fail():
    rows = _rows()
    assert sum(1 for r in rows if judge_item(r, "").get("ok")) == 0


def test_board610_v2_has_610_items_without_domain():
    bench = load_bench(ROOT, "v2")
    assert len(bench) == 610
    dims = {it.get("dim") for it in bench.values()}
    assert "domain" not in dims
    bench1 = load_bench(ROOT, "v1")
    assert len(bench1) == 610
