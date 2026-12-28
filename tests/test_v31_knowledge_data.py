# -*- coding: utf-8 -*-
"""Unit tests for the V31 knowledge/facts data builder (pure helpers)."""
from __future__ import annotations

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    p = ROOT / "ops/sft/_build_v31_knowledge_data.py"
    spec = importlib.util.spec_from_file_location("kb_v31_builder", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_clean_prompt_strips_qa_wrapper():
    m = _load()
    assert m.clean_prompt("问：中国最长的河流是哪条？ 答：") == "中国最长的河流是哪条？"
    assert m.clean_prompt("  问： 人体最大的器官是什么？ ") == "人体最大的器官是什么？"
    assert m.clean_prompt("太阳从哪边升起？") == "太阳从哪边升起？"


def test_clean_answer_strips_wrapper_and_whitespace():
    m = _load()
    assert m.clean_answer("答： 长江 ") == "长江"
    assert m.clean_answer("问：x？ 答： 北京\n") == "北京"
    assert m.clean_answer("多行\n答案  合并") == "多行 答案 合并"


def test_bad_answer_filters_refusals_and_nsfw():
    m = _load()
    assert m.bad_answer("")
    assert m.bad_answer("你未提供具体法律名称，无法确定")
    assert m.bad_answer("建议您咨询专业律师")
    assert m.bad_answer("男朋友的那个有些粗")
    assert not m.bad_answer("长江")
    assert not m.bad_answer("萧")


def test_eval_screen_exact_and_near():
    m = _load()
    scr = m.EvalScreen(["中国最长的河流是哪条？", "人体最大的器官是什么？"])
    assert scr.check("中国最长的河流是哪条？")
    assert scr.check("问：中国最长的河流是哪条？ 答：")
    assert not scr.check("太阳从哪边升起？")
