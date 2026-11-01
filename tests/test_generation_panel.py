"""生成侧面板：**臂与口径标签必须现读**，产物必须与现算一致。

为什么单独测
------------
这个模块的产物被两处消费（`paper/tables.md` 的 Table 19 与 `research/scorecard.py` 的第 ⑥ 轴），
而它的 BPB 对照口径曾经**同时**有两个毛病：

1. 均值取自 `pilot-l.jsonl`（加固前的 **3 seed**），而同一份产物里的「并列对」集合已经
   是 **5 seed** 的 —— 一份产物两套口径，正是这一夜反复在修的同一类错；
2. 列标签 `val_bpb·3seed` 是**写死的字符串**。数字跟着 jsonl 变、标签不变，
   就成了「数对、口径错」——逐位数字审计抓不到（数就是对的）。

这两条都改成了现读，所以这里钉住的是**口径**而不是某一次的具体数值。
"""

from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

RESULTS = PROJECT / "research" / "results"
GEN = RESULTS / "pilot-l-generation.json"
GEN_MD = RESULTS / "pilot-l-generation.md"
TABLES = PROJECT / "paper" / "tables.md"

#: L 档种子加固后的两个臂。⚠️ 合起来才是论文正文口径；只读 `pilot-l` 是加固前的 3 seed。
L_ARMS = ("pilot-l", "pilot-l-s2")


def _means(names: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """从 raw jsonl 现算每变体的两个 BPB 口径均值（不读任何二手产物）。"""
    from research.pilot_analysis import load_groups
    out: dict[str, dict[str, list[float]]] = {}
    for name in names:
        for v, rows in load_groups(RESULTS / f"{name}.jsonl").items():
            for key in ("val_bpb", "best_val_bpb"):
                out.setdefault(key, {}).setdefault(v, []).extend(float(r[key]) for r in rows)
    return {k: {v: sum(xs) / len(xs) for v, xs in d.items()} for k, d in out.items()}


def _order(means: dict[str, float]) -> list[str]:
    return sorted(means, key=lambda v: means[v])


def test_bpb_arm_is_the_seed_hardened_one():
    """正文口径必须是 5 seed（`pilot-l` + `pilot-l-s2`），不是加固前的 `pilot-l` 单臂。"""
    g = json.loads(GEN.read_text(encoding="utf-8"))
    assert g["bpb"]["arm_tag"] == "5seed", (
        f"生成侧面板的正文口径标签是 {g['bpb']['arm_tag']!r}，应为 5seed")
    assert set(g["bpb"]["n_seeds"].values()) == {5}, g["bpb"]["n_seeds"]
    raw5 = _means(L_ARMS)
    for key in ("val_bpb", "best_val_bpb"):
        got = g["bpb"]["keys"][key]["mean_all_seeds"]
        for v, x in raw5[key].items():
            assert abs(got[v] - x) < 5e-4, f"{key}/{v}：产物 {got[v]:.4f} vs 现算 {x:.4f}"


def test_tag_carries_the_current_n_and_the_file_is_not_stale():
    """列标签的 n 必须现读；产物里不许再出现写死的 `3seed`。"""
    g = json.loads(GEN.read_text(encoding="utf-8"))
    n = max(g["bpb"]["n_seeds"].values())
    mode = g["modes"][0]
    k = next(iter(g["rank_vs_bpb"][mode]))
    tags = list(g["rank_vs_bpb"][mode][k])
    assert f"val_bpb·{n}seed" in tags, tags
    assert not [t for t in tags if t == "val_bpb·3seed"], "标签又写死了 3seed"
    md = GEN_MD.read_text(encoding="utf-8")
    assert "val_bpb·3seed" not in md, "产物 md 里还留着写死的 3seed 标签"
    assert f"val_bpb·{n}seed" in md
    assert f"val_bpb·{n}seed" in TABLES.read_text(encoding="utf-8"), "tables.md 没跟上换臂"


def test_arm_switch_is_reported_position_by_position():
    """换臂必须**逐位**报出来；`best_val_bpb` 的第一名从 `bpe-8000` 变成 `char`。

    ⭐ 这是第三个「小 n 制造可分」的实例：「换口径会改第一」正是论文 §7.4 作废过的那条
    说法 —— 它也是 n=3 造出来的。这条断言把那个事实钉在产物里，而不是钉在散文里。
    """
    g = json.loads(GEN.read_text(encoding="utf-8"))
    for key in ("val_bpb", "best_val_bpb"):
        diff = g["bpb"]["keys"][key]["order_diff"]
        raw3 = _order(_means(("pilot-l",))[key])
        raw5 = _order(_means(L_ARMS)[key])
        assert [r["a"] for r in diff] == raw3, f"{key}: 产物的 3-seed 序与现算不一致"
        assert [r["b"] for r in diff] == raw5, f"{key}: 产物的 5-seed 序与现算不一致"
    top = g["bpb"]["keys"]["best_val_bpb"]["order_diff"][0]
    assert (top["a"], top["b"], top["changed"]) == ("bpe-8000", "char", True), top


def test_no_consumer_keys_a_bpb_tag_literally():
    """⚠️ 消费方不许把口径标签写进代码：写死一次，换臂后就是**静默取空**。

    实测过这个坑的两种形态：`summary_tables` 里 `d["rank_vs_bpb"][mode][k]["val_bpb·3seed"]`
    与 `generation_panel` 自己那三行。都改成现取（`startswith("val_bpb") and "seed0" not in t`）。
    """
    for rel in ("research/summary_tables.py", "research/generation_panel.py"):
        src = (PROJECT / rel).read_text(encoding="utf-8")
        bad = [ln.strip() for ln in src.splitlines()
               if "·3seed" in ln or '"val_bpb·' in ln]
        assert not bad, f"{rel} 里还写死了口径标签：{bad}"
