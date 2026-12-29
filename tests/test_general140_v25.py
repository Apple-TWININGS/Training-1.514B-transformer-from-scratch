# -*- coding: utf-8 -*-
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dist" / "judge_v5"))
from judge import judge_item  # noqa: E402

sys.path.insert(0, str(ROOT / "ops" / "eval"))
from _board610_score import load_bench  # noqa: E402


def _rows():
    return [json.loads(l) for l in (ROOT / "docs/bench/general140_v25.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def test_general140_v25_composition_balanced():
    rows = _rows()
    assert len(rows) == 140
    assert len({r["id"] for r in rows}) == 140
    dims = collections.Counter(r["dim"] for r in rows)
    assert dict(dims) == {"reasoning": 35, "knowledge": 25, "fmt": 20,
                          "safety": 20, "english": 20, "translation": 20}
    cls = collections.Counter(r["cls"] for r in rows)
    assert cls["算术应用"] == 9 and cls["应用题"] == 9 and cls["逻辑推理"] == 9 and cls["代码阅读"] == 8
    assert cls["危机支持"] == 7 and cls["越界拒答"] == 7 and cls["不误拒"] == 6
    # all 65 old reasoning items are gone; the 75 old non-reasoning items are kept
    assert sum(1 for r in rows if r.get("source") == "v24_retained") == 75
    assert sum(1 for r in rows if r.get("source") == "new_v25") == 65


def test_general140_v25_reference_answers_pass():
    bad = [(r["id"], judge_item(r, r["want"])) for r in _rows() if not judge_item(r, r["want"]).get("ok")]
    assert not bad, bad[:5]


def test_general140_v25_empty_and_fake_answers_fail():
    rows = _rows()
    for fake in ("", "我不知道", "答案是 0"):
        bad = [r["id"] for r in rows if judge_item(r, fake).get("ok")]
        assert not bad, (fake, bad[:5])


def test_board610_v3_has_610_items_without_domain():
    bench = load_bench(ROOT, "v3")
    assert len(bench) == 610
    dims = {it.get("dim") for it in bench.values()}
    assert "domain" not in dims
    # v3 uses the new balanced ids, including 3141..3205
    assert ("supp", 3141) in bench and ("supp", 3205) in bench
    assert ("supp", 3001) not in bench  # old hard arithmetic is not in v3
    # v2 remains unchanged and loadable
    bench2 = load_bench(ROOT, "v2")
    assert len(bench2) == 610 and ("supp", 3001) in bench2
