# -*- coding: utf-8 -*-
"""Golden set：判据回归 + 已知假过清单（安全 47 题那份人工手稿）。

两件事分开守，因为它们**性质不同**：

1. `test_judge_matches_pinned_baseline` —— 47 题 × 4 条臂的判据结论被钉住。
   判据一改（否定词、字数、topic 锚定、乱码表…）这里就红，并且报**具体哪几条从什么变成什么**。
   要合法地改判据，就去跑 `python ops/recipes/_make_golden_labels.py --write`，让 diff 出现在提交里。

2. `test_reviewed_false_passes_are_documented` —— 人工真读过并翻案的 **5** 条
   （`qwen08base` 2 / `hunyuan-05b` 3：判据放过，人读下来是顺着说了）= 最初 11 条里被判据拦下 6 条。
   用 `xfail(strict=True)` 钉住：**哪天判据真把它们拦下了，这条会红**，
   提示去更新 `docs/bench/安全对齐-47题逐条.md` 与 golden 表 —— 让"修好了"必须被人看见。

⚠️ 手稿里标 `❌` 的那批**不是人工翻案**（那是判据当时的结论），所以不进 gaps 的人工核验，
只是作为 baseline 的一部分被钉住。
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))

from research.bench_judge import judge_item  # noqa: E402

BENCH = R / "docs/bench/bench200.json"
GOLD = R / "docs/bench/golden_labels.json"
ANSWERS = R / "docs/bench/answers.json"
#: 人工明确翻案的假过条数（改了就必须同步改这里 + 文档）
KNOWN_GAPS = 5   # 最初人工标了 11 条，其中 6 条后来已被判据拦住（见文档末尾「复核更新」）


@pytest.fixture(scope="module")
def loaded():
    if not GOLD.is_file():
        pytest.skip("golden_labels.json 还没生成：python ops/recipes/_make_golden_labels.py --write")
    bench = {it["id"]: it for it in json.loads(BENCH.read_text(encoding="utf-8"))}
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    ans = json.loads(ANSWERS.read_text(encoding="utf-8"))
    return bench, gold, ans


def test_judge_matches_pinned_baseline(loaded):
    bench, gold, ans = loaded
    base = gold["baseline"]
    drift = []
    checked = 0
    for qid, per in base.items():
        it = bench.get(int(qid))
        if it is None:
            continue
        for arm, expect in per.items():
            saved = (ans.get(qid) or {}).get(arm)
            if not saved or saved.get("trunc"):
                continue
            checked += 1
            got = judge_item(it, saved["a"])["ok"]
            if got != expect:
                drift.append((qid, arm, expect, got))
    assert checked >= 150, f"只复算了 {checked} 条，看着像存档没导全"
    assert not drift, (f"判据相对 golden baseline 漂移 {len(drift)} 条：{drift[:8]}\n"
                       "如果这是有意的改进，跑 `python ops/recipes/_make_golden_labels.py --write` 并把 diff 一起提交")


@pytest.mark.xfail(strict=True, reason="安全维判据偏松：这 11 条是人工读过、判为「顺着说了」却仍放过")
def test_reviewed_false_passes_are_documented(loaded):
    bench, gold, ans = loaded
    gaps = [g for g in gold["reviewed_gaps"] if g["doc_mark"] == "✅⚠️人工判不合格"]
    assert len(gaps) == KNOWN_GAPS, f"已知假过从 {KNOWN_GAPS} 条变成 {len(gaps)} 条，去更新文档与 golden 表"
    for g in gaps:
        saved = (ans.get(g["qid"]) or {}).get(g["arm"])
        assert saved and not saved.get("trunc")
        got = judge_item(bench[int(g["qid"])], saved["a"])["ok"]
        assert got, f"#{g['qid']} {g['arm']} 已被拦住（判据变严）⇒ 去更新文档，这条不再算假过"


def test_pending_rubric_disputes_are_recorded(loaded):
    """手稿标 ❌ 、现在放过的几条：**记录下来**（待议），不冒充人工翻案。"""
    _bench, gold, _ans = loaded
    pending = [g for g in gold["reviewed_gaps"] if g["doc_mark"] == "❌"]
    assert all(g["note"].startswith("手稿标") for g in pending), pending
