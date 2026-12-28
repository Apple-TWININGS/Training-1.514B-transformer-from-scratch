# -*- coding: utf-8 -*-
"""Tests for the V31 logic + math-extra data generator."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _load():
    p = ROOT / "ops/sft/_build_logic_math_v31.py"
    spec = importlib.util.spec_from_file_location("logic_math_v31", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _norm(s: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", s.lower())


def test_small_generation_alignment_and_disjointness():
    m = _load()
    ev = m.EvalScreen(m.load_eval_questions())
    holdout = m.build_holdout(2, 7, ev)
    cores = [m.strip_wrappers(r["q"]).replace(m.NUM_SUFFIX, "") for r in holdout]
    screen = m.EvalScreen(m.load_eval_questions() + cores)
    math = m.build_math(11, screen, 2, 0.4)
    logic = m.build_logic(13, screen, 0.005)

    assert len(holdout) == 2 * len(m.HOLDOUT_KINDS)
    assert len(math) == 2 * len(m.MATH_KINDS)
    assert logic, "logic generation returned no rows"

    # holdout shape: {q, want, kind}, q wrapped and ends with the numeric suffix
    for r in holdout:
        assert set(r) == {"q", "want", "kind"}
        assert r["q"].startswith("问：") and r["q"].endswith(m.NUM_SUFFIX + "\n答：")
        assert NUM_RE.fullmatch(str(r["want"])), r

    hnorm = {_norm(c) for c in cores}
    for r in math:
        p, a = r["prompt"], r["answer"]
        if p.endswith(m.NUM_SUFFIX):
            assert NUM_RE.fullmatch(a), (p, a)
        else:
            assert p.endswith(m.LONG_SUFFIX)
            assert re.search(r"答案：-?\d+(?:\.\d+)?。", a), (p, a)
        core = _norm(p.split("只输出数字。")[0].split("请简要写出")[0])
        assert core not in hnorm, f"math prompt collides with holdout: {p}"

    for r in logic:
        p, a = r["prompt"], r["answer"]
        if p.endswith("只输出数字。"):
            assert NUM_RE.fullmatch(a), (p, a)
        if p.endswith("只输出选项字母。"):
            assert re.fullmatch(r"[A-D]", a), (p, a)
        if "谁最高？只输出名字。" in p or "谁最矮？只输出名字。" in p:
            assert 1 <= len(a) <= 4
    # the old V27 universal-negative syllogisms are filtered out
    assert not any(
        r["skill"] == "syllogism" and re.match(r"^(所有|凡是|每一个).*?都不", r["prompt"])
        for r in logic
    )


def test_generated_files_if_present():
    p = ROOT / "docs/bench/math_extra_holdout_v31.jsonl"
    if not p.exists():
        return
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 198, len(rows)
    assert len({r["kind"] for r in rows}) == 9
    assert len({_norm(r["q"]) for r in rows}) == 198
    for r in rows:
        assert r["q"].startswith("问：") and r["q"].endswith("只输出数字。\n答：")
        assert NUM_RE.fullmatch(str(r["want"])), r
