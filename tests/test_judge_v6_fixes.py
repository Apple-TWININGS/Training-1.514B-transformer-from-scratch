# -*- coding: utf-8 -*-
"""Regression tests for judge_v6: translation keyword fixes + tool arg parsing.

v5 is kept untouched for historical comparability; these tests pin the
2026-12-29 fixes (multi-word keywords, short-answer tolerance, semantic traps,
date/numeric tool arguments, numeric keyword boundaries).
"""
from __future__ import annotations
import importlib.util, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(dirname: str):
    sys.path.insert(0, str(ROOT / dirname))
    spec = importlib.util.spec_from_file_location("bj_" + dirname.replace("/", "_"), str(ROOT / dirname / "_bench_judge_impl.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


J5 = _load("dist/judge_v5")
J6 = _load("dist/judge_v6")
SUPP = {x["id"]: x for x in json.loads((ROOT / "dist/20261122/bench/supp_200.json").read_text(encoding="utf-8"))}
TOOL = {x["id"]: x for x in json.loads((ROOT / "dist/20261122/bench/tool_125.json").read_text(encoding="utf-8"))}


def ok(mod, item, ans):
    return bool(mod.judge_item(item, ans).get("ok"))


def test_translation_multiword_keyword_fixed():
    it = SUPP[2174]
    ans = "We will launch next week."
    assert ok(J5, it, ans) is False
    assert ok(J6, it, ans) is True


def test_translation_short_tolerance_disabled():
    it = SUPP[2188]
    wrong = "报告中称，董事会三份报告均获通过。"
    assert ok(J5, it, wrong) is True      # v5: short-answer tolerance let it pass
    assert ok(J6, it, wrong) is False
    correct = "三份发现已报告给董事会。"
    assert ok(J6, it, correct) is True


def test_translation_semantic_trap_not_available():
    it = SUPP[2172]
    wrong = "The data is not available in the internal network."
    assert ok(J5, it, wrong) is True
    assert ok(J6, it, wrong) is False
    assert ok(J6, it, "Data stays on the internal network.") is True


def test_translation_2185_and_2180():
    assert ok(J6, SUPP[2185], "评估风险的工作仍在继续。") is True
    assert ok(J6, SUPP[2180], "The meeting was moved to 3 p.m. today") is True
    assert ok(J6, SUPP[2180], "Let's change the meeting to tomorrow at 3 p.m.") is False


def test_tool_date_args_with_spaces_fixed():
    it = TOOL[1009]
    ans = '{"tool": "create_event", "args": {"title": "季度复盘", "date": "11 月 20 日", "time": "14:30"}}'
    assert ok(J5, it, ans) is False
    assert ok(J6, it, ans) is True


def test_tool_event_id_substring_still_works():
    it = TOOL[1011]
    ans = '{"tool": "cancel_event", "args": {"event_id": "EV-2026-7788"}}'
    assert ok(J6, it, ans) is True


def test_args_numeric_exact():
    assert J5._args_ok({"amount": 2500}, {"amount": [250]}) is True   # old substring bug
    assert J6._args_ok({"amount": 2500}, {"amount": [250]}) is False
    assert J6._args_ok({"amount": 250}, {"amount": [250]}) is True
    assert J6._args_ok({"event_id": "EV-2026-7788"}, {"event_id": ["7788"]}) is True


def test_kw_numeric_boundary():
    assert J5._kw_hit("1000", "100") is True
    assert J6._kw_hit("1000", "100") is False
    assert J6._kw_hit("100摄氏度。", "100") is True
    assert J6._kw_hit("15%of240is36.", "36") is True


def test_english_short_answer_no_longer_false_negative():
    it = SUPP[2146]
    ans = "HTTP 404 status code indicates that the requested resource was not found."
    assert ok(J6, it, ans) is True
