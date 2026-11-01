"""报告标题的档数必须**由产物派生**，不许写死。

``notes_probe_eval.render_md`` 的 H1 曾经写死「在**五档** checkpoint 上」。这条线不只服务
五档 —— SFT 批量那条线是 3 档（base / sft_bulk_A / sft_bulk_B），同一个渲染器渲出来的
报告会顶着一个**假标题**，而里面每一个数字都是对的。这种错最难被发现：它不报错、
也不自相矛盾，只有把标题与产物对起来看才知道。

⚠️ 顺带把另一件事变成可执行的检查：已提交的 ``notes-probe-mc.md`` 说「5 档」是**实话**，
因为它的 ``notes-probe-eval.json`` 的 ``stages`` 正好是五档（base / cpt_old / cpt_new /
sft / dpo）。哪天有人拿另一条线的产物渲出同名 md，标题这一行会对不上。
"""

from __future__ import annotations

import functools
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research import notes_probe_eval as NPE  # noqa: E402

EVAL_JSON = PROJECT / "research" / "results" / "notes-probe-eval.json"
MC_MD = PROJECT / "research" / "results" / "notes-probe-mc.md"


@functools.lru_cache(maxsize=None)
def _rep(stages: frozenset | None = None) -> dict:
    """由**已提交的**评测 JSON 建报告；``stages`` 非空时只留这几档。"""
    ev = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    if stages is not None:
        ev["stages"] = {k: v for k, v in ev["stages"].items() if k in stages}
    return NPE.build_report(ev)


def _title(rep: dict) -> str:
    return NPE.render_md(rep).splitlines()[0]


def test_the_title_states_the_real_stage_count():
    """五档的报告说五档 —— 档数取自 ``stages``，不是常量。"""
    rep = _rep()
    assert len(rep["stages"]) == 5, rep["stages"]
    assert "在 5 档 checkpoint 上" in _title(rep)


def test_a_three_stage_report_does_not_keep_the_five_stage_title():
    """3 档的报告必须自己说 3 档。写死「五档」的那一版在这里是**假话**。"""
    rep = _rep(frozenset({"base", "cpt_old", "cpt_new"}))
    assert len(rep["stages"]) == 3, rep["stages"]
    first = _title(rep)
    assert "在 3 档 checkpoint 上" in first, first
    assert "五档" not in first, f"档数写死的标题又回来了：{first}"


def test_the_committed_mc_md_title_matches_its_json():
    """已提交的那份 md 的标题必须与它自己的 json 对得上（这份是 5 档）。

    这条是「同名产物被换成了另一条线」的最小探针：文件名一样、表也照渲，
    只有标题这一行会露馅（3 档的 md 顶着一个 5 档的标题）。
    """
    assert MC_MD.is_file(), f"找不到 {MC_MD}"
    committed = MC_MD.read_text(encoding="utf-8").splitlines()[0]
    assert committed == _title(_rep()), committed
