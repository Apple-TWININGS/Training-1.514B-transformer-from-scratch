"""runbook 里的数字也要能被重算 —— 它是**照着操作**的那份文档。

为什么和 `test_draft_claims.py` 分开：那份管论文，这份管 runbook（上机流程）。
runbook 里的数字更容易过期，因为它同时还描述**正在变化的状态**（哪个臂在跑、
进度如何）。实测抓到过一个：runbook 写「字节密度假象 121%~193%」，
而生成的表给的是 121.1%–195.1% —— 两份副本、一份过期，而人眼很难发现
两个百分数相差 2 个百分点。

这里钉住三类：
1. **结论性数字**（ρ、零假设均值、密度假象区间、重抽样跨度）必须等于生成值；
2. **进度表**里声称的 run 数必须等于结果文件里实际的行数；
3. 过期描述（「L 档未跑」这种）不许再出现 —— 状态变了就要改。
"""

from __future__ import annotations

import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research.pilot_analysis import (  # noqa: E402
    load_groups,
    matched_bpb_rho_by_replicate,
    null_replicate_report,
    rho_table,
)

RUNBOOK = PROJECT / "docs" / "runbook-pilot.md"
RESULTS = PROJECT / "research" / "results"


def _text() -> str:
    return RUNBOOK.read_text(encoding="utf-8")


def _merge(names: list[str]) -> dict:
    out: dict = {}
    for n in names:
        for v, rows in load_groups(RESULTS / f"{n}.jsonl").items():
            out.setdefault(v, []).extend(rows)
    return out


WIKI_MAIN = ["pilot-s", "pilot-s2", "pilot-s3", "pilot-s4"]


def test_runbook_exists_and_is_a_real_doc():
    assert RUNBOOK.is_file()
    assert len(_text().splitlines()) > 400


def test_density_artefact_range_matches_the_generator():
    """「121%~195%」必须等于 Table 7 里 BPE 的极值（这里曾经写成 193%）。"""
    from research.summary_tables import table_density

    pcts = []
    for line in table_density().splitlines():
        if line.startswith("| ") and "`bpe" in line:
            for cell in line.strip("|").split("|")[2:]:
                cell = cell.strip()
                if cell.endswith("%"):
                    pcts.append(float(cell[:-1]))
    lo, hi = round(min(pcts)), round(max(pcts))
    m = re.search(r"(\d{3})%~(\d{3})%", _text())
    assert m, "runbook 里找不到密度假象的区间"
    assert (int(m.group(1)), int(m.group(2))) == (lo, hi), (
        f"runbook 写 {m.group(1)}%~{m.group(2)}%，生成器实际 {lo}%~{hi}%"
    )


def test_wiki_main_arm_rho_matches():
    """×3 那三个 ρ 必须来自 9-run 主臂（这个错误曾经写进 README）。"""
    want = {}
    for r in rho_table(_merge(WIKI_MAIN)):
        if not r.get("missing"):
            want[r["label"]] = tuple(round(r["modes"][m]["all"], 3)
                                     for m in ("raw", "adjusted", "normalized"))
    text = _text()
    m = re.search(r"rare_free ρ = ([+−-][\d.]+) / ([+−-][\d.]+) / ([+−-][\d.]+)", text)
    assert m, "runbook 里找不到 rare_free 的三个 ρ"
    got_free = tuple(float(x.replace("−", "-")) for x in m.groups())
    free = next(v for k, v in want.items() if "自由" in k)
    assert got_free == free, f"runbook 写 {got_free}，主臂实际 {free}"

    m2 = re.search(r"rare_bound ρ = ([+−-][\d.]+) / ([+−-][\d.]+) / ([+−-][\d.]+)", text)
    assert m2, "runbook 里找不到 rare_bound 的三个 ρ"
    got_bound = tuple(float(x.replace("−", "-")) for x in m2.groups())
    bound = next(v for k, v in want.items() if "固定" in k)
    assert got_bound == bound, f"runbook 写 {got_bound}，主臂实际 {bound}"


def test_zero_point_summary_matches_the_null_arm():
    """「零点无系统偏置」后面那个 −0.0154 / +0.0030 与 t 必须现算一致。"""
    text = _text()
    m = re.search(r"wiki ([−-][\d.]+)（t = ([\d.]+)）、md-mix ([+−-][\d.]+)"
                  r"（t = ([\d.]+)）", text)
    assert m, "runbook 里找不到零假设的 8 组结论"
    wiki = null_replicate_report(load_groups(RESULTS / "pilot-nullrep.jsonl"))
    mdmix = null_replicate_report(load_groups(RESULTS / "pilot-nullrep-md.jsonl"))
    assert abs(float(m.group(1).replace("−", "-")) - wiki["pooled_mean"]) < 5e-4
    assert abs(float(m.group(2)) - wiki["t_vs_zero"]) < 5e-3
    assert abs(float(m.group(3).replace("−", "-")) - mdmix["pooled_mean"]) < 5e-4
    assert abs(float(m.group(4)) - mdmix["t_vs_zero"]) < 5e-3


def test_resampling_spread_matches_the_generator():
    """「跨度 ≤0.114」必须等于逐网格复算里扣假象口径的最大跨度。"""
    text = _text()
    m = re.search(r"跨度 ≤([\d.]+)", text)
    assert m, "runbook 里找不到重抽样跨度的上界"
    claimed = float(m.group(1))

    spans = []
    for arm in ("pilot-winrep", "pilot-winrep-md"):
        rep = matched_bpb_rho_by_replicate(load_groups(RESULTS / f"{arm}.jsonl"))
        assert rep.get("available"), f"{arm} 的逐网格复算不可用"
        spans += [d["adj_span"] for d in rep["probes"].values()]
    worst = max(spans)
    assert abs(claimed - round(worst, 3)) < 1e-9, (
        f"runbook 写 ≤{claimed}，生成器最大跨度是 {worst:.3f}"
    )
    assert all(s == s for s in spans), "有 nan 跨度"


def test_progress_table_counts_match_the_result_files():
    """进度表里的「各变体 N run」必须等于结果文件里的实际行数。

    这张表此前错过：`pilot-s-md` 的 seeds 3–5 其实早就跑完了，
    而表里还写着「🔄 补跑中」。过期状态比错数字更容易误导 ——
    读的人会以为还要等，或者以为某个臂的数据不全。

    ⚠️ 两个统计口径都要认，因为它们描述的东西不同：
      * `pilot-s / s2 / s3` 在表里是**一行**，写的是三个臂合起来的 9 run；
      * `pilot-s-md` 是**单独一个臂**，写的是它自己的 6 run。
    第一版对前者也要求「每个臂 9 run」，直接失败 —— 表并没错，是我读错了表。
    """
    text = _text()

    # wiki 的 S 臂：表里是**一行**，写的是这些臂合起来的 run 数。
    # ⚠️ 不能写 `len(WIKI_MAIN) * per_arm["pilot-s"]` —— 那个式子默认所有臂的
    #    run 数相同，而种子加固臂 `pilot-s4` 是 11 run、老三个臂各 3 run。
    #    实测：按旧式子算出 12，而真实合并数是 20，于是测试会报一个**并不存在**
    #    的数字差异，看起来像 runbook 过期，其实是测试自己在算错。
    per_arm = {}
    for arm in WIKI_MAIN:
        g = load_groups(RESULTS / f"{arm}.jsonl")
        counts = {len(rs) for rs in g.values()}
        assert len(counts) == 1, f"{arm} 的各变体 run 数不一致：{counts}"
        per_arm[arm] = counts.pop()
    merged = sum(per_arm.values())
    assert f"各变体 {merged} run" in text, (
        f"wiki 这些臂合起来每个变体 {merged} run（{per_arm}），runbook 里没有这个数字"
    )

    # md-mix 单臂
    g = load_groups(RESULTS / "pilot-s-md.jsonl")
    counts = {len(rs) for rs in g.values()}
    assert len(counts) == 1, f"pilot-s-md 的各变体 run 数不一致：{counts}"
    n = counts.pop()
    assert f"各变体 {n} run" in text, (
        f"pilot-s-md 实际每个变体 {n} 个 run，runbook 的进度表里没有这个数字"
    )


def test_stale_status_phrases_are_gone():
    """「补跑中」这类状态一旦过期就必须删掉 —— 它描述的是过去。"""
    text = _text()
    assert "补跑中" not in text, "进度表里还留着过期的「补跑中」"
    assert "L 档未跑" not in text, "L 档已经在跑，状态描述过期"
