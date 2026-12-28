# -*- coding: utf-8 -*-
"""Tests for the V35 Chinese Reasoning v1 split, the math_v34 mix recipe and the
Chinese-reasoning evaluator (gold-only, no model weights needed)."""
from __future__ import annotations

import collections
import importlib.util
import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HOLDOUT = ROOT / "docs/bench/chinese_reasoning_holdout_v34.jsonl"
TARGETS = {"代数": 215, "几何": 100, "物理": 75, "概率": 50, "数列": 40, "逻辑推理": 20}
UNIQUE = {"代数": 215, "几何": 61, "物理": 75, "概率": 10, "数列": 40, "逻辑推理": 1}
TOKENIZER = ROOT / "tokenizer65k/tokenizer.json"
NON_WORD = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _norm(s: str) -> str:
    return NON_WORD.sub("", str(s or "").lower())


@pytest.fixture(scope="module")
def ev():
    return _load("ops/eval/_eval_chinese_reasoning.py", "eval_cn_v34")


@pytest.fixture(scope="module")
def builder():
    return _load("ops/sft/_build_v34_math_data.py", "build_v34_math_data")


@pytest.fixture(scope="module")
def mix():
    return _load("ops/sft/_build_expert_mix_v23.py", "build_expert_mix_v23_v35")


def _holdout_rows() -> list[dict]:
    return [json.loads(l) for l in HOLDOUT.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------------------
# generated holdout file
# ---------------------------------------------------------------------------
def test_holdout_exists_with_500_rows_and_exact_strata():
    assert HOLDOUT.is_file(), "run ops/sft/_build_v34_math_data.py on 002 and copy docs/bench holdout"
    rows = _holdout_rows()
    assert len(rows) == 500
    assert collections.Counter(r["category"] for r in rows) == TARGETS
    assert len({r["id"] for r in rows}) == 500
    for r in rows:
        assert {"id", "q", "answer", "category", "difficulty", "gold"} <= set(r)
        assert str(r["q"]).strip() and str(r["answer"]).strip()
        # q is the bare question; the evaluator adds 问：…\n答：
        assert not str(r["q"]).startswith("问：")
        assert str(r["gold"]).strip()
        assert r["difficulty"] in {"简单", "中等", "困难"}
        if "prompt_key" in r:
            assert r["prompt_key"] == _norm(r["q"])


def test_holdout_unique_question_counts():
    rows = _holdout_rows()
    by = collections.defaultdict(set)
    for r in rows:
        by[r["category"]].add(r.get("prompt_key") or _norm(r["q"]))
    assert {c: len(v) for c, v in by.items()} == UNIQUE
    assert len({r.get("prompt_key") or _norm(r["q"]) for r in rows}) == 402


def test_holdout_gold_is_extractable_and_self_grades(ev):
    rows = _holdout_rows()
    bad = []
    for r in rows:
        assert ev.extract_final_answer(r["answer"]) == r["gold"], r["id"]
        ok, got, why = ev.grade(r["gold"], r["answer"])
        if not ok:
            bad.append((r["id"], got, why))
    assert not bad
    cats = {r["category"] for r in rows}
    assert cats == set(TARGETS)
    # every gold in this holdout is numeric (the text-only logic prompt "好事是甲做的"
    # is not the logic prompt selected here; its grading rule is covered below)
    assert all(ev.numbers_in(r["gold"]) for r in rows)


def test_gold_only_eval_100pct_with_unique_metric(ev, tmp_path):
    out = tmp_path / "gold.json"
    raw = tmp_path / "gold.raw.jsonl"
    rc = ev.main(["--gold-only", "--data", str(HOLDOUT), "--out", str(out), "--raw-out", str(raw)])
    assert rc == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["mode"] == "gold_only"
    assert d["n_rows"] == 500 and d["n_unique"] == 402
    assert d["ok_rows"] == 500 and d["ok_unique"] == 402
    assert d["rate_unique"] == 1.0
    assert {c: v["n_unique"] for c, v in d["by_category"].items()} == UNIQUE
    assert {c: v["n_rows"] for c, v in d["by_category"].items()} == TARGETS
    assert d["by_category"]["逻辑推理"]["ok_unique"] == 1
    assert d["by_category"]["逻辑推理"]["n_rows"] == 20
    recs = [json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(recs) == 500 and all(r["raw"] for r in recs)
    assert len(d["records"]) == 500 and all(r["raw"] for r in d["records"])


def test_eval_limit_smoke(ev, tmp_path):
    out = tmp_path / "limit20.json"
    rc = ev.main(["--gold-only", "--data", str(HOLDOUT), "--limit", "20", "--out", str(out)])
    assert rc == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["n_rows"] == 20 and d["n_unique"] == 20
    assert d["ok_rows"] == 20


def test_eval_accepts_math_extra_style_rows(ev, tmp_path):
    data = tmp_path / "math_extra_mini.jsonl"
    data.write_text(
        json.dumps({"q": "问：1 吨等于多少千克？只输出数字。\n答：", "want": "1000", "kind": "unit_mass"},
                   ensure_ascii=False) + "\n"
        + json.dumps({"q": "问：圆的半径为 3 厘米，面积是多少平方厘米？（π 取 3.14）只输出数字。\n答：",
                      "want": "28.26", "kind": "geometry_area"}, ensure_ascii=False) + "\n",
        encoding="utf-8")
    out = tmp_path / "mini.json"
    rc = ev.main(["--gold-only", "--data", str(data), "--out", str(out)])
    assert rc == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["n_rows"] == 2 and d["ok_rows"] == 2
    assert set(d["by_category"]) == {"unit_mass", "geometry_area"}
    assert d["records"][0]["prompt"].startswith("问：1 吨")


# ---------------------------------------------------------------------------
# split builder logic (synthetic data, no 002 needed)
# ---------------------------------------------------------------------------
def _mini_rows() -> list[dict]:
    spec = [("代数", 0, 1), ("代数", 1, 2), ("代数", 2, 5),
            ("几何", 0, 2), ("几何", 1, 3),
            ("逻辑推理", 0, 5), ("逻辑推理", 1, 5)]
    rows = []
    for cat, g, size in spec:
        for i in range(size):
            rows.append({
                "id": f"{cat}-{g}-{i}",
                "instruction": f"{cat} 第{g}题",
                "response": f"解：\n答案：{g * 10 + i}",
                "category": cat, "difficulty": "中等",
            })
    return rows


def _mini_targets() -> dict:
    return {"代数": 2, "几何": 2, "逻辑推理": 3}


def test_select_holdout_group_stratified_and_leak_free(builder):
    rows = _mini_rows()
    targets = _mini_targets()
    hold, keys, info = builder.select_holdout(rows, targets, seed=7)
    train = builder.split_train(rows, hold, keys)

    assert collections.Counter(r["category"] for r in hold) == targets
    # 代数: size-1 + one row of size-2; 几何: size-2; 逻辑推理: 3 rows of one size-5 group
    assert len(hold) == 7
    assert len(keys) == 4
    assert {c: len({builder.norm_prompt(r["instruction"]) for r in hold if r["category"] == c})
            for c in targets} == {"代数": 2, "几何": 1, "逻辑推理": 1}
    assert info["代数"]["duplicate_rows_excluded_from_train"] == 1
    assert info["几何"]["duplicate_rows_excluded_from_train"] == 0
    assert info["逻辑推理"]["duplicate_rows_excluded_from_train"] == 2

    # whole groups of every held-out prompt are gone from train
    hold_prompts = {builder.norm_prompt(r["instruction"]) for r in hold}
    train_prompts = {builder.norm_prompt(r["instruction"]) for r in train}
    assert not (hold_prompts & train_prompts)
    assert not ({r["id"] for r in hold} & {r["id"] for r in train})
    assert len(train) == 23 - 7 - 3 == 13
    assert "代数 第1题" not in {r["instruction"] for r in train}
    # one of the two logic groups is held out; the other one stays in train
    assert len({r["instruction"] for r in train if r["category"] == "逻辑推理"}) == 1

    # deterministic for the same seed
    hold2, keys2, _ = builder.select_holdout(rows, targets, seed=7)
    assert [r["id"] for r in hold2] == [r["id"] for r in hold]
    assert keys2 == keys


def test_split_builder_main_writes_expected_formats(builder, tmp_path):
    src = tmp_path / "src.jsonl"
    with src.open("w", encoding="utf-8") as f:
        for r in _mini_rows():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out_train = tmp_path / "train.gated.jsonl"
    out_hold = tmp_path / "hold.jsonl"
    out_repo = tmp_path / "hold_repo.jsonl"
    out_sum = tmp_path / "summary.json"
    rc = builder.main([
        "--src", str(src), "--out-train", str(out_train), "--out-holdout", str(out_hold),
        "--out-holdout-repo", str(out_repo), "--out-summary", str(out_sum),
        "--tok", str(tmp_path / "no_tokenizer.json"), "--seed", "7",
        "--targets-json", json.dumps(_mini_targets(), ensure_ascii=False),
    ])
    assert rc == 0
    train = [json.loads(l) for l in out_train.read_text(encoding="utf-8").splitlines() if l.strip()]
    hold = [json.loads(l) for l in out_hold.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(train) == 13 and len(hold) == 7
    assert out_hold.read_bytes() == out_repo.read_bytes()
    for r in train:
        assert set(r) == {"prompt", "answer", "tag", "group", "skill"}
        assert r["tag"] == "math_v34"
        assert r["group"] == "domain:chinese_reasoning"
        assert r["skill"] in _mini_targets()
        assert r["prompt"] not in {h["q"] for h in hold}
    for r in hold:
        assert {"id", "q", "answer", "category", "difficulty", "gold", "prompt_key"} <= set(r)
        assert r["gold"] == r["answer"].split("答案：")[-1]
    summary = json.loads(out_sum.read_text(encoding="utf-8"))
    assert summary["holdout"]["rows"] == 7
    assert summary["holdout"]["unique_prompts"] == 4
    assert summary["train"]["rows"] == 13
    assert summary["train"]["unique_prompts"] == 3
    assert summary["leakage_guard"]["rows_dropped_from_9640_for_group_purity"] == 3
    assert summary["leakage_guard"]["exact_prompt_overlap_train_vs_holdout"] == 0
    assert summary["gold"]["self_check_failed"] == 0


# ---------------------------------------------------------------------------
# mix recipe
# ---------------------------------------------------------------------------
def test_math_v34_recipe_config(mix):
    assert mix.DOMAIN_SOURCES["math_v34"] == [
        ("chinese_reasoning", "reasoning/chinese_reasoning_train_v34.gated.jsonl", "math_v34"),
        ("math_extra_v31", "reasoning/math_extra_v31.gated.jsonl", "math_extra_v31"),
    ]
    assert mix.DEFAULT_SHARES["math_v34"] == {"chinese_reasoning": 0.642, "math_extra_v31": 0.358}
    assert abs(sum(mix.DEFAULT_SHARES["math_v34"].values()) - 1.0) < 1e-9
    assert mix.DEFAULT_REPLAY_SHARES["math_v34"] == {
        "safety_eq": 0.19, "agent": 0.08, "english_fmt": 0.08, "v5_replay": 0.19,
        "creative": 0.13, "knowledge": 0.30, "fmt_halluc": 0.03,
    }
    assert "math_v34" in mix.NO_PROMPT_DEDUPE
    assert mix.MAX_REPEATS["math_v34"] == {"chinese_reasoning": 4, "math_extra_v31": 4}
    assert mix.DEFAULT_TARGET_DOMAIN_TOKENS["math_v34"] == 6_000_000
    # no arithmetic / vertical / GSM / logic sources in the V35 domain
    srcs = {s for s, _, _ in mix.DOMAIN_SOURCES["math_v34"]}
    assert srcs == {"chinese_reasoning", "math_extra_v31"}


def test_mix_builder_smoke_keeps_duplicates_and_oversamples(mix, tmp_path):
    if not TOKENIZER.is_file():
        pytest.skip(f"tokenizer not available: {TOKENIZER}")
    gated = tmp_path / "gated"
    (gated / "reasoning").mkdir(parents=True)
    with (gated / "reasoning" / "chinese_reasoning_train_v34.gated.jsonl").open("w", encoding="utf-8") as f:
        for i in range(20):
            f.write(json.dumps({
                "prompt": f"中文推理 第{i % 4}题", "answer": f"答案：{i}",
                "tag": "math_v34", "group": "domain:chinese_reasoning",
                "skill": "代数" if i % 2 == 0 else "几何",
            }, ensure_ascii=False) + "\n")
    with (gated / "reasoning" / "math_extra_v31.gated.jsonl").open("w", encoding="utf-8") as f:
        for i in range(10):
            f.write(json.dumps({
                "prompt": f"extra question {i}", "answer": str(100 + i),
                "tag": "math_extra_v31", "skill": "algebra_linear",
            }, ensure_ascii=False) + "\n")
    teacher = tmp_path / "teacher.jsonl"
    teacher.write_text("", encoding="utf-8")
    replay = tmp_path / "replay.jsonl"
    tags = ["e_safety", "agent_tool", "e_english_vocab", "v5_replay", "e_creative", "e_cred",
            "fmt_halluc_syn"]
    with replay.open("w", encoding="utf-8") as f:
        for i in range(49):
            f.write(json.dumps({
                "prompt": f"replay prompt {i}", "answer": "replay answer " * 6,
                "tag": tags[i % len(tags)],
            }, ensure_ascii=False) + "\n")
    out = tmp_path / "mix.jsonl"
    rc = mix.main([
        "--domain", "math_v34", "--gated-dir", str(gated), "--teacher", str(teacher),
        "--tok", str(TOKENIZER), "--min-score", "0.0",
        "--no-teacher-sources", "chinese_reasoning,math_extra_v31",
        "--replay-mix", str(replay), "--no-eval-screen",
        "--target-domain-tokens", "600", "--repeat-json",
        json.dumps({"chinese_reasoning": 2, "math_extra_v31": 4}),
        "--shares-json", json.dumps({"chinese_reasoning": 0.6, "math_extra_v31": 0.4}),
        "--domain-share", "0.72", "--steps", "1", "--seed", "7",
        "--out", str(out),
    ])
    assert rc == 0
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    summary = json.loads(pathlib.Path(str(out) + ".summary.json").read_text(encoding="utf-8"))
    assert summary["prompt_dedupe"] is False
    assert summary["target_domain_tokens"] == 600
    domain = [r for r in rows if str(r.get("group", "")).startswith("domain:")]
    replay_rows = [r for r in rows if str(r.get("group", "")).startswith("replay:")]
    assert domain and replay_rows
    # oversampling: more selected rows than available rows in both sources
    sd = summary["domain_sources"]
    assert sd["chinese_reasoning"]["rows"] > sd["chinese_reasoning"]["available_rows"]
    assert sd["math_extra_v31"]["rows"] > sd["math_extra_v31"]["available_rows"]
    # prompt duplicates are kept (4 unique Chinese prompts over more than 20 rows)
    zh = [r for r in domain if r["group"] == "domain:chinese_reasoning"]
    assert len({r["prompt"] for r in zh}) == 4
    assert len(zh) > 20
    # skill is carried through; the two sources are the only domain groups
    assert {r["group"] for r in domain} == {"domain:chinese_reasoning", "domain:math_extra_v31"}
    assert {r["skill"] for r in zh} == {"代数", "几何"}
    assert {r["tag"] for r in domain} == {"math_v34", "math_extra_v31"}
    # tiny budgets overshoot by up to +64 tokens per replay bucket, so the share
    # is only approximate here; the 002 run reports actual_domain_share=0.720
    assert 0.60 < summary["actual_domain_share"] <= 0.72
    assert summary["max_repeats"] == {"chinese_reasoning": 2, "math_extra_v31": 4}


# ---------------------------------------------------------------------------
# final-answer extraction
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("解：\n圆的面积 S = 3.14 × 9 = 28.26\n\n答案：面积 S = 28.26", "面积 S = 28.26"),
    ("答案：x = 3。", "x = 3"),
    ("先算……\n答案：a_9=17，S_9=81", "a_9=17，S_9=81"),
    ("答案：x=1\n验证：代入成立", "x=1"),
    ("最终答案：4/8（50.0%）", "4/8（50.0%）"),
    ("所以 x₁ = -9，x₂ = 1", "x₁ = -9，x₂ = 1"),
    ("方程组的解为：\n  x = 8\n  y = -7", "x = 8，y = -7"),
    ("结论：好事是甲做的。", "好事是甲做的"),
    ("", ""),
])
def test_extract_final_answer(ev, text, expected):
    assert ev.extract_final_answer(text) == expected


@pytest.mark.parametrize("gold,got,ok", [
    # plain numbers / units
    ("x = 3", "答案：x = 3", True),
    ("x = 3", "答案：3", True),
    ("x = 3", "答案：x > 3", False),
    ("x = 3", "不知道", False),
    ("x = 3", "答案：3，4", False),
    ("面积 S = 78.5", "答案：78.5平方厘米", True),
    ("面积 S = 78.5", "答案：S=78.5", True),
    ("物体的加速度为2.0m/s²", "答案：2.0 m/s²", True),
    ("物体的加速度为2.0m/s²", "答案：2.0", True),
    ("物体的加速度为2.0m/s²", "答案：3.0 m/s²", False),
    # multi-answer / labels
    ("a_9=17，S_9=81", "答案：a_9=17，S_9=81", True),
    ("a_9=17，S_9=81", "答案：S_9=81，a_9=17", True),
    ("a_9=17，S_9=81", "答案：17，81", True),
    ("a_9=17，S_9=81", "答案：a_9=17", False),
    ("a_9=17，S_9=81", "答案：a_9=17，S_9=81，d=2", False),
    ("x = 7，y = 4", "答案：x=7，y=4", True),
    ("x = 7，y = 4", "答案：x=7", False),
    ("x = 7，y = 4", "答案：x=4，y=7", False),
    ("x₁ = -9，x₂ = 1", "答案：x=-9或x=1", True),
    ("x₁ = -9，x₂ = 1", "答案：-9，1", True),
    ("x₁ = -9，x₂ = 1", "答案：x=1，x=-9", True),
    ("x₁ = -9，x₂ = 1", "答案：x=9，x=1", False),
    # inequalities: direction matters
    ("x > 3.5", "答案：x > 3.5", True),
    ("x > 3.5", "答案：x < 3.5", False),
    ("x > 3.5", "答案：3.5", False),
    ("{x | x > -0.75}", "答案：x>-0.75", True),
    # fractions / percentages / surds / decimals
    ("4/8（50.0%）", "答案：1/2", True),
    ("4/8（50.0%）", "答案：0.5", True),
    ("4/8（50.0%）", "答案：50%", True),
    ("4/8（50.0%）", "答案：3/8", False),
    ("AB = √149", "答案：AB = 12.21", True),
    ("AB = √149", "答案：AB = 13", False),
    ("AB = √149", "答案：√149", True),
    ("AB = √125", "答案：5√5", True),
    ("AB = √149", "答案：12", False),
    # Chinese numerals
    ("84", "答案：八十四", True),
    ("1/3", "答案：三分之一", True),
    ("38.5%", "答案：百分之三十八点五", True),
    ("5年后", "答案：5", True),
    ("绳子原长20米", "答案：20", True),
    # text-only gold
    ("好事是甲做的", "答案：甲", True),
    ("好事是甲做的", "答案：甲做的好事", True),
    ("好事是甲做的", "答案：丙", False),
    ("好事是甲做的", "答案：不是甲做的", False),
])
def test_grade(ev, gold, got, ok):
    got_ok, extracted, why = ev.grade(gold, got)
    assert got_ok is ok, (gold, got, extracted, why)


def test_numbers_in_labels_and_surds(ev):
    assert ev.numbers_in("a_9=17，S_9=81") == pytest.approx([17.0, 81.0])
    assert ev.numbers_in("AB = √149") == pytest.approx([149 ** 0.5])
    assert ev.numbers_in("5√5") == pytest.approx([5 * 5 ** 0.5])
    assert ev.numbers_in("x₁ = -9，x₂ = 1") == pytest.approx([-9.0, 1.0])
    assert ev.numbers_in("4/8（50.0%）") == pytest.approx([0.5, 50.0, 0.5])
    assert ev.numbers_in("2.0m/s²") == pytest.approx([2.0])
