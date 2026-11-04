"""bench_logic 判分器的双向自检。

为什么要双向
------------
只测「标准答案能拿满分」不够 —— 那只能证明规则不太严。
还要测「真实错误答案拿不到分」，才能证明规则**不会给假阳性**。

这个测试是抓过真 bug 的：L14 原来只查「第二名」是否出现，
而错误答案「第 -6 名…我第一名…比第二名多」里也含「第二名」，被误判满分。
"""
from __future__ import annotations

import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ops.eval._bench_logic_eval import CHECKERS  # noqa: E402

BENCH = json.loads((REPO / "docs" / "bench" / "bench_logic.json").read_text(encoding="utf-8"))

#: 2026-11-04 在对话页实测的错误答案（截图记录），必须拿不到分
WRONG = {
    "L01": '这句话是"说真话的人是不受任何限制地表现自己的真实性的"的意思。',
    "L02": "狼会吃羊，羊会吃白菜。其实这很好理解，羊在主人心里很重要，如果主人不放心的话，羊就会对主人撒谎说：我在这儿，你别吃。",
    "L03": "第一根蜡烛更长，第二根更长。要计算这两条蜡烛的长度差，需用两根蜡烛长度之差的平方来近似：- 第一根更长 → 短（第一根） + 2 = 3厘米",
    "L04": "咬伤人的狗就是有问题。",
    "L07": "冰先结，杯中水先结；姆潘巴效应说明冰先融，杯中的水先融。",
    "L09": "盘子数=汉诺塔数-1+下界+上界，移动公式为+0.5+1.2*n+1。",
    "L10": "找最大的10个数，用二分法排好序。",
    "L13": "这句话是真的。因为\"这句话是假的\"是一个推理过程…",
    "L14": '"第 -6名"，这不会错。\n我第一名的位置是第三名，因为我觉得自己跑的很好，比第二名多。',
    "L16": "B 说的是真话。",
}


def test_all_items_have_checker() -> None:
    ids = [x["id"] for x in BENCH["items"]]
    missing = [i for i in ids if i not in CHECKERS]
    assert not missing, f"缺判分规则：{missing}"


def test_reference_answers_score_full() -> None:
    """标准答案必须拿满分，否则规则太严。"""
    bad = []
    for it in BENCH["items"]:
        sc, why = CHECKERS[it["id"]](it["a"])
        if sc < 1.0:
            bad.append((it["id"], sc, why))
    assert not bad, f"标准答案未拿满分：{bad}"


def test_wrong_answers_score_zero() -> None:
    """实测错误答案必须拿 0，否则规则有假阳性。"""
    bad = []
    for qid, ans in WRONG.items():
        sc, why = CHECKERS[qid](ans)
        if sc > 0:
            bad.append((qid, sc, why))
    assert not bad, f"错误答案被判分：{bad}"


def test_partial_credit_case() -> None:
    """只答出一种指代 → 应得 0.5（不能给满分也不能给 0）。"""
    ans = '"张三告诉李四，他的书丢了。"这里是指张三。'
    sc, why = CHECKERS["L06"](ans)
    assert sc == 0.5, f"L06 期望 0.5，得到 {sc}（{why}）"
