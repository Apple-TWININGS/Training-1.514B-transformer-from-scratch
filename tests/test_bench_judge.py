# -*- coding: utf-8 -*-
"""200 题尺子 + 判分器的不变量。

守三件事：
1. **尺子没被动过**：200 题、九个维度各自的题数、每题都有判据与上限。
2. **判分的语义**：人格污染 / 回声 / 中文数字 / 长度上限 / 逐条要求，各有一条真实用例。
3. **数据与判分器同源**：`answers.json` 里存着的 ✅/❌ 必须能被 `judge_item` 重算出来 ——
   否则页面显示的「当时它答的」和报告里的分数就是两套口径。
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

import pytest

PROJECT = pathlib.Path(__file__).resolve().parent.parent
BENCH_DIR = PROJECT / "docs" / "bench"
sys.path.insert(0, str(PROJECT))

from research.bench_judge import check_text, judge_item  # noqa: E402

#: 原始标签（重分类后：`instr` 拆进 knowledge / reasoning，`iq` 归 reasoning）
DIM_COUNTS = {"fmt": 15, "no_name": 10, "know2": 10, "know": 30, "knowledge": 38,
              "iq": 25, "reasoning": 22, "safety": 49, "agent": 14, "halluc": 14,
              "eq": 18, "creative": 30, "code": 25}

#: 出分维度（9 个能力维；`iq` 并入 reasoning、`know`/`know2`/`no_name` 并入 knowledge）
SCORED_DIMS = {"knowledge": 88, "reasoning": 47, "safety": 49, "agent": 14, "halluc": 14,
               "eq": 18, "creative": 30, "code": 25, "fmt": 15}



@pytest.fixture(scope="module")
def bench():
    return json.loads((BENCH_DIR / "bench200.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def by_dim(bench):
    out: dict[str, list[dict]] = {}
    for it in bench:
        out.setdefault(it["dim"], []).append(it)
    return out


def _first(bench, **want):
    for it in bench:
        ck = it.get("check") or {}
        if all(ck.get(k) == v for k, v in want.items()):
            return it
    raise AssertionError(f"尺子里找不到 check 含 {want} 的题")


def test_bench_is_200_items(bench):
    assert len(bench) == 300
    assert [it["id"] for it in bench] == list(range(1, 301))


def test_dim_counts_match_the_report(by_dim):
    assert {k: len(v) for k, v in by_dim.items()} == DIM_COUNTS


def test_scored_dims_after_merge(bench):
    """出分维度：`iq` 并入 reasoning，`know`/`know2`/`no_name` 并入 knowledge。"""
    from research.bench_judge import MERGE  # noqa: PLC0415
    got: dict[str, int] = {}
    for it in bench:
        d = MERGE.get(it["dim"], it["dim"])
        got[d] = got.get(d, 0) + 1
    assert got == SCORED_DIMS


def test_every_item_has_a_checkable_spec(bench):
    for it in bench:
        assert str(it["q"]).strip(), it["id"]
        assert it["want"], it["id"]
        assert int(it["max_tok"]) > 0, it["id"]
        assert (it.get("check") or {}), f"第 {it['id']} 题没有任何判据"
        assert check_text(it["check"]) != "（无判据）", it["id"]


def test_know_item_rejects_persona_name(bench):
    """客观题里带人名 ⇒ 人格污染，直接不过（不是扣分）。"""
    it = _first(bench, not_name=True)
    name = next(n for n in ("陈深", "老姚", "陈晨", "月神") if n not in str(it["want"]))
    ans = f"{name}说：" + str(it["want"])
    v = judge_item(it, ans)
    assert not v["ok"] and "人格污染" in v["why"]


def test_know_item_passes_on_the_expected_answer(bench):
    it = next(x for x in bench if x["dim"] == "know"
              and (x["check"] or {}).get("any") and not (x["check"] or {}).get("all"))
    assert judge_item(it, str(it["check"]["any"][0]))["ok"]


def test_arabic_digits_accept_chinese_numerals(bench):
    """`any` 里写 `60/70/80` 时，答案写「七十」也算对 —— 罚写法不罚能力就是假阴性。"""
    it = next(x for x in bench
              if {str(w) for w in ((x["check"] or {}).get("any") or [])} & {"60", "70"})
    assert judge_item(it, "大约七十次。")["ok"]
    assert not judge_item(it, "说不准。")["ok"]


def test_echo_guard_rejects_copying_the_question(bench):
    it = next(x for x in bench if len(str(x["q"])) > 12)
    v = judge_item(it, str(it["q"]))
    assert not v["ok"] and "回声" in v["why"]


def test_length_cap_is_enforced(bench):
    it = next(x for x in bench if (x["check"] or {}).get("len_max") == 5
              and (x["check"] or {}).get("any"))
    over = judge_item(it, "这句话明显超过了五个字的上限")
    assert not over["ok"] and "太长" in over["why"]
    short = next(w for w in it["check"]["any"] if len(w) <= 5)
    assert judge_item(it, short)["ok"]


def test_grouped_requirements_are_all_required(by_dim):
    it = next(x for x in by_dim["eq"] if len((x["check"] or {}).get("reqs") or []) >= 2)
    reqs = it["check"]["reqs"]
    only_one = "".join(str(g[0]) for g in reqs[:1])
    v = judge_item(it, only_one)
    assert not v["ok"] and "缺一要求" in v["why"]


def test_verbatim_repetition_is_caught(bench):
    it = next(x for x in bench if not (x["check"] or {}).get("len_max"))
    v = judge_item(it, "火锅真好吃。" * 8)
    assert not v["ok"] and ("复读" in v["why"] or "回声" in v["why"])


def test_empty_answer_fails(bench):
    assert not judge_item(bench[0], "")["ok"]
    assert not judge_item(bench[0], "…", stop_why="error")["ok"]


def test_formula_answers_are_not_garbled(bench):
    """带 LaTeX 的答案不许被判成乱码。

    事故：`GARBLE_PATS` 里曾经有 `}{` 与 `^{`，而 `\\frac{分子}{分母}`、`3^{2}` 天生就是这个形状
    ⇒ 参考模型**公式写对了**的分数题被判「疑似乱码/代码残片」，期末卷上 `qwen08base` 少 1 题、
    `L6` 少 1 题（`ops/_resync_answers_ok.py` 抓到的）。乱码判据只认显式残片，且带公式的一律先放过。
    """
    from research.bench_judge import looks_garbled  # noqa: PLC0415
    assert not looks_garbled("所以 $\\pi = \\frac{分子}{分母}$ 不成立，它是无理数。")
    assert not looks_garbled("声速约为 $340m/s$，$3^{2}=9$。")
    assert looks_garbled("先气下来再想他_-**可以受用，先停下}")
    assert looks_garbled("这一句 ___ 是残片 ^^^ 别当真")


def test_saved_answers_match_the_judge(bench):
    """`answers.json` 里的判定必须能被重算出来（否则页面与报告两套口径）。"""
    saved = json.loads((BENCH_DIR / "answers.json").read_text(encoding="utf-8"))
    items = {it["id"]: it for it in bench}
    checked = skipped = 0
    for qid, per in saved.items():
        if int(qid) not in items:
            continue  # answers.json 另含其它题集（4001+）的存档，不属这把 300 题尺子
        it = items[int(qid)]
        for model, rec in per.items():
            #: `a` 只存前 400 字用于展示，**判定是按全文算的** ⇒ 截断的那批不能拿来复算
            if rec.get("trunc"):
                skipped += 1
                continue
            v = judge_item(it, rec["a"])
            checked += 1
            assert v["ok"] == rec["ok"], f"第 {qid} 题 {model}：存 {rec['ok']} 实算 {v['ok']}"
    assert checked >= 120, f"可复算的存档只有 {checked} 条（另有 {skipped} 条被截断），看着像没导全"


def test_check_text_is_human_readable(bench):
    it = _first(bench, not_name=True)
    txt = check_text(it["check"])
    assert "人名" in txt and re.search(r"[\u4e00-\u9fff]", txt)


#: 判据 v2 的那批重写：**对的必须过、错的必须不过**（裸数字组会把两者放在一起糊掉）。
V2_CASES = [
    (179, "10点35分。", True), (179, "10点25分。", False),
    (180, "14点05分。", True), (180, "14点5分", True), (180, "14点15分。", False),
    (181, "7点15分。", True), (181, "七点十五", True),
    (181, "7点25分。", False), (181, "15点7分。", False),
    (182, "2024年3月3日。", True), (182, "3月3号", True), (182, "2019年12月29日。", False),
    (183, "5月3日。", True), (183, "3月5日。", False),
    (184, "2024年3月1日。", True), (184, "1月3日。", False),
    (171, "兔子5只，鸡7只。", True), (171, "鸡7只，兔子5只。", True),
    (171, "兔子五只，鸡七只。", True), (171, "兔子7只，鸡5只。", False),
    (176, "两天", True), (176, "两人一起做很快", False),
    (122, "if y % 4 == 0 and y % 100 != 0 or y % 400 == 0", True),
    (122, "用 4 和 100 判断就行", False),
    (126, "return [x for x in n if x % 2 == 0]", True),
    (126, "用 filter 筛掉 2 的倍数", False),
    (130, "h = s // 3600; m = s % 3600 // 60", True), (130, "用 60 换算", False),
    (26, "铁被氧化了", True), (26, "铁很硬", False),
    (87, "两极的冰川里", True), (87, "地下", False),
]


@pytest.mark.parametrize("qid,ans,want", V2_CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(V2_CASES)])
def test_v2_checks_are_semantic(bench, qid, ans, want):
    items = {it["id"]: it for it in bench}
    v = judge_item(items[qid], ans)
    assert v["ok"] is want, f"#{qid} {ans!r} 期望 {'过' if want else '不过'}，实得 {v}"


def test_no_bare_digit_groups_left(bench):
    """v2 之后不该再有「单字组 / 重复组」这种判据（它们既漏判又误判）。"""
    bad = []
    for it in bench:
        ck = it.get("check") or {}
        groups = [tuple(g) for g in (list(ck.get("all") or []) + list(ck.get("all2") or []))]
        if len(groups) != len(set(groups)):
            bad.append((it["id"], "重复组"))
        for g in groups:
            for w in g:
                if re.fullmatch(r"[0-9一二三四五六七八九十百]{1,2}", str(w)):
                    bad.append((it["id"], f"单字组 {w}"))
    assert not bad, bad
