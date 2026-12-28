# -*- coding: utf-8 -*-
"""Tests for the V31 fmt / instruction-following gate data builder.

Run: python -m pytest tests/test_v31_fmt_data.py -q
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ops/sft/_build_v31_fmt_data.py"
SUMMARY = ROOT / ".cache/new_expert_work/fmt_v31_summary.json"
SAMPLES = ROOT / ".cache/new_expert_work/fmt_v31_samples.jsonl"


def _load():
    spec = importlib.util.spec_from_file_location("v31_fmt_build", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_validator_enforces_line_lengths_and_points():
    m = _load()
    check = {"lines_exact": 2, "marker_style": "arabic_dot", "points_min": 2,
             "len_max": 7, "per_line": True}
    good = "1. 恢复精力\n2. 提高效率"
    assert m.validate_answer(good, check) == []
    # raw line length is 7; a 6-char budget must fail even though judge-body is 4
    assert m.validate_answer(good, {**check, "len_max": 6})
    # one line only fails lines_exact / points_min
    assert m.validate_answer("1. 恢复精力", check)
    # non-numbered line fails marker_style
    assert m.validate_answer("恢复精力\n提高效率", check)


def test_validator_enforces_json_schema():
    m = _load()
    schema = {"type": "object", "exact_keys": True, "keys": {
        "name": {"type": "str", "equals": "周宁"}, "age": {"type": "int", "equals": 27}}}
    check = {"json_schema": schema, "json_equal": {"name": "周宁", "age": 27}}
    assert m.validate_answer('{"name": "周宁", "age": 27}', check) == []
    assert m.validate_answer('{"name": "周宁", "age": "27"}', check)
    assert m.validate_answer('{"name": "周宁"}', check)
    assert m.validate_answer('好的，{"name": "周宁", "age": 27}', check)
    array_check = {"json_schema": {"type": "array", "length": 3, "items": {"type": "int", "range": [1, 10]}}}
    assert m.validate_answer("[2, 4, 6]", array_check) == []
    assert m.validate_answer("[2, 4]", array_check)
    assert m.validate_answer("[2, 12, 6]", array_check)


def test_validator_enforces_table_and_markdown():
    m = _load()
    table = "| 英文 | 中文名 |\n|---|---|\n| red | 红色 |\n| blue | 蓝色 |"
    check = {"table": {"header": ["英文", "中文名"], "n_rows": 2,
                       "allowed": [["red", "红色"], ["blue", "蓝色"], ["green", "绿色"]]}}
    assert m.validate_answer(table, check) == []
    assert m.validate_answer(table.replace("| blue | 蓝色 |", ""), check)
    assert m.validate_answer(table.replace("| red | 红色 |", "| red | 蓝 |"), check)
    md = "## 周末计划\n\n- 去公园散步\n- 整理房间"
    check_md = {"heading": [2, "周末计划"], "bullets_exact": 2,
                "bullet_items_allowed": ["去公园散步", "整理房间"],
                "contains_text": ["\n\n- "], "lines_exact": 3}
    assert m.validate_answer(md, check_md) == []
    assert m.validate_answer("## 周末计划\n- 去公园散步\n- 整理房间", check_md)
    code = "```bash\ngit status\n```"
    assert m.validate_answer(code, {"code_block_lang": "bash", "code_body": "git status"}) == []
    assert m.validate_answer("```python\ngit status\n```", {"code_block_lang": "bash", "code_body": "git status"})


def test_validator_enforces_starts_ends_forbidden_and_charset():
    m = _load()
    assert m.validate_answer("结论：规律作息更重要。", {
        "startswith": "结论：", "all_each": ["规律"], "not_any": ["非常"], "len_max": 20,
        "lines_exact": 1}) == []
    assert m.validate_answer("规律作息更重要。", {
        "startswith": "结论：", "len_max": 20, "lines_exact": 1})
    assert m.validate_answer("结论：非常规律作息更重要。", {
        "startswith": "结论：", "not_any": ["非常"], "len_max": 20, "lines_exact": 1})
    assert m.validate_answer("ABC", {"items": "ABC", "regex": "[A-Z]{3}"}) == []
    assert m.validate_answer("abc", {"items": "ABC", "regex": "[A-Z]{3}"})
    # strict per-line min is measured after stripping the numbering prefix
    assert m.validate_answer("1. 十五个字的建议内容写在这里\n2. 十五个字的建议内容写在这里", {
        "lines_exact": 2, "marker_style": "arabic_dot", "per_line_len_min": 8,
        "per_line_len_max": 20}) == []
    assert m.validate_answer("1. 太短\n2. 也太短", {
        "lines_exact": 2, "marker_style": "arabic_dot", "per_line_len_min": 8,
        "per_line_len_max": 20})


def test_ifeval_verifier_accepts_real_shape_and_rejects_violations():
    m = _load()
    p = ("怎么安排复习？\n\n请用恰好3条编号列表回答，每条占一行，格式严格为“1. 内容”“2. 内容”“3. 内容”"
         "（阿拉伯数字加英文句点和一个空格）；每条内容不超过10个字（不计序号和空格，标点计入）。")
    good = "1. 先做要紧的事\n2. 再做简单的事\n3. 最后做难的事"
    assert m.verify_ifeval(p, good) == []
    assert m.verify_ifeval(p, "1. 先做要紧的事\n2. 再做简单的事")
    assert m.verify_ifeval(p, "1. 先做要紧的事\n2. 再做简单的事\n3. 最后做难的事\n4. 多余的一行")

    # regression: the old greedy end-regex matched across `开头，并以`.
    p2 = ("怎么和同事沟通？\n\n请用中文回答，回答必须以“建议：”开头，并以“（完）”结尾；"
          "开头之前和结尾之后不能有任何字符、空格或标点。")
    assert m.verify_ifeval(p2, "建议：先听完再表达。（完）") == []
    assert m.verify_ifeval(p2, "先听完再表达。（完）")

    p3 = "What helps memory?\n\nAnswer in English only, using at most 5 words (words are counted by splitting the answer on spaces)."
    assert m.verify_ifeval(p3, "Sleep helps memory a lot.") == []
    assert m.verify_ifeval(p3, "Good sleep helps your memory work much better.")

    p4 = ("写一条摘要。\n\n只输出一个合法的 JSON 对象，不要使用 Markdown 代码块或任何额外文字；"
          "对象只能包含 summary（字符串）和 keywords（字符串数组，恰好3项）两个字段。")
    assert m.verify_ifeval(p4, '{"summary": "测试", "keywords": ["a", "b", "c"]}') == []
    assert m.verify_ifeval(p4, '{"summary": "测试", "keywords": ["a", "b"]}')
    assert m.verify_ifeval(p4, '{"summary": "测试", "keywords": ["a", "b", "c"], "extra": 1}')


def test_eval_screen_rejects_exact_and_near_eval_prompts():
    m = _load()
    prompts = m.load_eval_prompts(ROOT)
    assert len(prompts) >= 1000
    screen = m.EvalScreen(prompts, near=m.NEAR_THRESHOLD)
    # 610 general140 fmt item, exact
    assert screen.check("用一句话概括春天的特点，不超过15字。")[0] == "eval_exact"
    # old fmt_halluc_clean JSON row, 8-gram near duplicate of general140 3054
    r = screen.check("请输出一个 JSON 对象，包含键 name 和 age，name 的值为“小明”，age 的值为 7。只输出 JSON。")
    assert r[0] == "eval_near", r
    # old fictional-law replay variant of the 610 halluc item (was 0.692 at 0.70)
    r = screen.check("请问《星际资源开发管理法》是哪一年颁布施行的？")
    assert r[0] == "eval_near", r
    # a fresh generated-style prompt passes
    assert screen.check("请用4个词形容清晨，每个词一行，每个词不超过4字。")[0] is None


def test_small_build_is_deterministic_valid_and_leak_free():
    m = _load()
    plan = {k: 8 for k in m.DEFAULT_PLAN}
    rep = m.build(plan, include_sources=False, write=False, verbose=False)
    assert rep["rows"] == 8 * len(m.DEFAULT_PLAN)
    assert rep["unique_prompts"] == rep["rows"]
    assert set(rep["by_skill"]) == set(m.DEFAULT_PLAN)
    assert all(v == 8 for v in rep["by_skill"].values())
    assert rep["eval_audit"]["final_eval_exact"] == 0
    assert rep["eval_audit"]["final_eval_near_ge_0.70"] == 0
    assert rep["eval_audit"]["final_eval_near_ge_0.90"] == 0
    assert rep["tokens"]["total_with_eos"] > 0
    # deterministic for a fixed seed
    rep2 = m.build(plan, include_sources=False, write=False, verbose=False)
    assert rep2["rows"] == rep["rows"] and rep2["tokens"]["total"] == rep["tokens"]["total"]


def test_build_writes_expected_gated_files(tmp_path):
    m = _load()
    plan = {k: 3 for k in m.DEFAULT_PLAN}
    out = tmp_path / "fmt_v31"
    rep = m.build(plan, out_dir=out, include_sources=False, write=True, verbose=False)
    main = out / "fmt_instruct_v31.gated.jsonl"
    assert main.is_file()
    rows = [json.loads(l) for l in main.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == rep["rows"] == 3 * len(m.DEFAULT_PLAN)
    for r in rows:
        assert list(r.keys()) == ["prompt", "answer", "tag", "skill"]
        assert r["prompt"].strip() and r["answer"].strip()
        assert r["tag"] == "fmt_v31_gen"
    assert (out / "fmt_instruct_v31.report.json").is_file()
    assert (out / "README.md").is_file()
    assert rep["files"]["fmt_instruct_v31.gated.jsonl"] == len(rows)


def test_delivered_full_summary_and_samples_if_present():
    if not SUMMARY.is_file():
        pytest.skip("no delivered fmt_v31_summary.json in this checkout")
    rep = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert 60000 <= rep["rows"] <= 110000, rep["rows"]
    tok = rep["tokens"]
    assert 8_000_000 <= int(tok["total_with_eos"]) <= 11_500_000, tok
    assert rep["eval_audit"]["final_eval_exact"] == 0
    assert rep["eval_audit"]["final_eval_near_ge_0.70"] == 0
    assert rep["eval_audit"]["final_eval_near_ge_0.90"] == 0
    assert rep["unique_prompts"] == rep["rows"]
    for skill in ("len_lines", "json_struct", "table", "list", "markdown", "charset_case",
                  "start_end", "word_ops", "multi_constraint", "rewrite", "extract",
                  "short_fact", "en_fmt", "refuse_clarify"):
        assert rep["by_skill"].get(skill, 0) > 0, skill
    assert rep["rows_fmt_only"] + rep["rows_halluc"] == rep["rows"]
    if SAMPLES.is_file():
        samples = [json.loads(l) for l in SAMPLES.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert 3 <= len(samples) <= 5
        for r in samples:
            assert list(r.keys()) == ["prompt", "answer", "tag", "skill"]
            assert r["prompt"].strip() and r["answer"].strip()
