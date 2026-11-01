"""L 档判决在**两个口径**下的并排复核：末点 ``val_bpb`` vs ``best_val_bpb``。

为什么必须做这件事
------------------
L 档已发表的判词全部建立在 ``val_bpb``（**末点**，即 LR 计划走完那一步）上：
runbook 那张表、Table 15、S→L 的 ρ。种子加固到 5 seed/变体（30 run）之后
这三样都动过 —— ρ 从 0.486 变 **0.543**，15 对的判词从 3/15 掉到 **0/15**。
30 个 run 里**有 8 个在训练后段发散**（`bpe-8000` seed0 从 best 1.4046
涨到末点 **1.7929**，+0.39 BPB）。于是末点口径的 σ 被这几条抓着：
`bpe-8000` σ = **0.1774**，而同一批数据在 ``best_val_bpb`` 口径下是 **0.0359**
（4.94×）。两个口径给出两个不同的误差棒 —— 而 σ 正是所有 t 的分母。

⚠️ **两条小样本说法在这里作废**（n=3 时成立、n=5 后不成立）：「两个口径的
σ 差 **12 倍**」（0.2434 vs 0.0197）只由 `bpe-8000` s0 一个 run 撑着，加固后
最大 4.94×；「换口径会改第一」（n=3 时 best 口径的第一是 `bpe-8000`）在 n=5 后
两个口径**都**指 `char`。**判词以本模块的产物为准，不要引用那两个旧数。**

这个模块不选边，它**两个都算**，并回答三个问题：

1. 每变体的均值/σ、15 对配对检验的三态判定、可分对数，在两个口径下各是多少；
2. S→L 的 Spearman ρ 在两个口径下各是多少；
3. 晚期发散是不是**变体相关**的（如果是，L 档的 σ 差异主要来自「发散程度不同」
   而不是「分词器敏感度不同」—— 那会直接改写 L 档的论断）。

顺带钉死一条容易误用的判据：``run_one`` 记的 ``val_bpb_rising`` **恒等于**
``val_bpb - best_val_bpb > 1e-4``。10 个评测点里取最小值必然低于末点，
所以它是布尔意义上的「几乎恒真」，**不能**用它否掉「发散幅度」这个真现象。

用法::

    python -m research.endpoint_vs_best \\
        --results research/results/pilot-l.jsonl \\
        --results research/results/pilot-l-s2.jsonl \\
        --evalwin research/results/pilot-l-evalwindows.json \\
        --s-results research/results/pilot-s.jsonl \\
        --s-results research/results/pilot-s2.jsonl \\
        --s-results research/results/pilot-s3.jsonl \\
        --s-results research/results/pilot-s4.jsonl \\
        --winrep research/results/pilot-winrep.jsonl \\
        --rerun-a research/results/pilot-s.jsonl \\
        --rerun-b research/results/pilot-s2.jsonl \\
        --out-json research/results/pilot-l-two-keys.json \\
        --out-md research/results/pilot-l-two-keys.md
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import statistics as st
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research import generation_panel as GP  # noqa: E402
from research.aggregate import spearman  # noqa: E402
from research.jsonl import describe_bad, read_jsonl  # noqa: E402
from research.pilot_analysis import pairwise_significance  # noqa: E402

#: 两个口径。``val_bpb`` 是**预注册**的那一个（runbook 的表与 Table 15 都用它）。
KEYS = ("val_bpb", "best_val_bpb")
KEY_LABEL = {"val_bpb": "末点 val_bpb", "best_val_bpb": "best_val_bpb（曲线最小值）"}

#: 判据是仓库既有的那一条，不另立阈值：``pilot_analysis`` 的 ``|t| ≥ 3.0``。
T_CRIT = 3.0

#: 「晚期发散」的**预注册**切点：末点比自己的 best 差 0.05 BPB 以上才算。
#: 取 0.05 ≈ 1.8 × Table 15 实测的最大跨网格 SD（0.028），明显超出评测噪声；
#: 且它与上一轮（n=18）用的值相同 —— 事后改阈值就是调参。
DIVERGED_BPB = 0.05

#: 阈值敏感性：结论不能吊在这一个数上。主口径取 DIVERGED_BPB，其余只作对照。
DIVERGED_SENSITIVITY = (0.0, 0.03, 0.05, 0.10, 0.15)

#: 刀刃区：|t| 落在这一带的对要**点名**。3.0 是判定线，上下 0.5 内就是「看着显著其实不稳」。
KNIFE_LO, KNIFE_HI = 2.5, 3.5

#: ``val_bpb_rising`` 的容差，抄自 ``research/runner.py`` —— 那边是唯一来源。
RISING_TOL = 1e-4


def load_merged(paths: list[pathlib.Path]) -> tuple[dict[str, list[dict]], dict]:
    """读多个结果 JSONL，按 ``run_id`` 去重后分组。

    去重是必要的：S 档的「n=20」臂由四个文件拼成，其中 ``pilot-s2`` 重跑了
    ``pilot-s`` 的 seed 0/1/2（复现性检查，不是新种子）。不去重就会把同一批
    seed 数两遍。重复的 ``run_id`` 与**同文件内的重复行**都记账返回。
    """
    seen: dict[str, dict] = {}
    groups: dict[str, list[dict]] = {}
    dup: list[str] = []
    for p in paths:
        rows, report = read_jsonl(p, require=("run_id", "variant", "val_bpb"))
        describe_bad(report)
        for r in rows:
            rid = str(r["run_id"])
            if rid in seen:
                dup.append(rid)
                continue
            seen[rid] = r
            groups.setdefault(str(r["variant"]), []).append(r)
    for v in groups:
        groups[v].sort(key=lambda r: int(r["seed"]))
    meta = {"files": [str(p) for p in paths], "n_rows": len(seen),
            "duplicate_run_ids": sorted(set(dup))}
    return groups, meta


def moments(groups: dict, key: str) -> dict[str, dict]:
    """每变体在 ``key`` 上的 n / 均值 / 样本 σ / min / max。"""
    out = {}
    for v in sorted(groups):
        xs = [float(r[key]) for r in groups[v]]
        out[v] = {"n": len(xs), "mean": st.fmean(xs),
                  "sigma": st.stdev(xs) if len(xs) > 1 else float("nan"),
                  "min": min(xs), "max": max(xs),
                  "spread": max(xs) - min(xs)}
    return out


def tri_state(p: dict) -> str:
    """三态判定。``significant`` 为 ``None`` 时是**无法判定**，不是「无差异」。"""
    if not p["decidable"]:
        return "无法判定"
    return "可分" if p["significant"] else "并列"


def pair_table(groups: dict, key: str) -> dict:
    """15 对配对检验 + 三态计数。判据用仓库既有的 ``pairwise_significance``。"""
    rows = pairwise_significance(groups, key)
    for r in rows:
        r["verdict"] = tri_state(r)
    n_sep = sum(1 for r in rows if r["verdict"] == "可分")
    n_par = sum(1 for r in rows if r["verdict"] == "并列")
    n_und = sum(1 for r in rows if r["verdict"] == "无法判定")
    return {"key": key, "pairs": rows, "n_pairs": len(rows),
            "n_separable": n_sep, "n_tied": n_par, "n_undecidable": n_und,
            "t_crit": T_CRIT}


def pairs_bonferroni(groups: dict, key: str) -> dict:
    """在既有三态判据之上补 Bonferroni —— **复用** ``generation_panel.tri_state_pairs``。

    为什么不自己写：那个函数已经把三件事做对了（逐键剔 nan、用 Welch–Satterthwaite df
    算 t 尾概率、把「两组都是常量」这种退化对比降级为无法判定）。自己再写一遍就是
    第二个判据源，而两份判据必然分叉。这里只把结果搬过来。
    """
    vals = {v: [float(r[key]) for r in groups[v]] for v in sorted(groups)}
    return GP.tri_state_pairs(vals)


def knife_edge(rows: list[dict], lo: float = KNIFE_LO, hi: float = KNIFE_HI) -> list[dict]:
    """|t| 落在判定线附近的配对 —— 它们是「换了合法口径就可能翻面」的那些。"""
    out = []
    for r in rows:
        t = r.get("t")
        if t is None or t != t:
            continue
        if lo <= t <= hi:
            out.append({"a": r["a"], "b": r["b"], "t": t, "delta": r["delta"],
                        "verdict": tri_state(r)})
    return sorted(out, key=lambda r: -r["t"])


def filter_by_gap(groups: dict, thresh: float) -> tuple[dict, list[dict]]:
    """剔除 ``末点 − best > thresh`` 的 run，返回 (留下的分组, 被剔掉的清单)。"""
    kept: dict[str, list[dict]] = {}
    dropped: list[dict] = []
    for v in sorted(groups):
        for r in groups[v]:
            gap = float(r["val_bpb"]) - float(r["best_val_bpb"])
            if gap > thresh:
                dropped.append({"variant": v, "seed": int(r["seed"]), "gap": gap})
            else:
                kept.setdefault(v, []).append(r)
    return kept, dropped


def two_versions(l_groups: dict, key: str, thresh: float) -> dict:
    """含 / 不含发散 run 两版：每变体 n、σ，以及 15 对的三态与 Bonferroni 计数。

    ⚠️ 两版**都必须报**，而且要并排。S 档那次的教训是 σ 被低估 ⇒ 两个「可分」是假的；
    于是「删掉发散 run」会制造**反方向**的错（σ 被人为压小、可分对数被推高）。
    只报其中一版，无论哪一版，都是在替读者选一个结论。
    """
    kept, dropped = filter_by_gap(l_groups, thresh)
    out = {"threshold": thresh, "dropped": dropped, "n_dropped": len(dropped),
           "versions": {}}
    for tag, g in (("含发散 run", l_groups), ("不含发散 run", kept)):
        if not g or any(len(v) < 2 for v in g.values()):
            out["versions"][tag] = {"available": False,
                                    "n_per_variant": {v: len(g.get(v, [])) for v in g}}
            continue
        m = moments(g, key)
        pt = pair_table(g, key)
        pb = pairs_bonferroni(g, key)
        out["versions"][tag] = {
            "available": True, "n_per_variant": {v: d["n"] for v, d in m.items()},
            "moments": m, "n_separable": pt["n_separable"],
            "n_tied": pt["n_tied"], "n_undecidable": pt["n_undecidable"],
            "n_separable_bonferroni": pb["n_sep_bonferroni"],
            "alpha_bonferroni": pb["alpha_bonferroni"],
            "knife_edge": knife_edge(pt["pairs"])}
    return out


def _composition_weights(k: int, cap: int, parts: int) -> list[tuple[tuple[int, ...], int]]:
    """把 ``k`` 个球放进 ``parts`` 个容量 ``cap`` 的盒：每个分布的权重 = ∏C(cap, k_i)。"""
    out: list[tuple[tuple[int, ...], int]] = []

    def rec(i: int, left: int, cur: list[int], w: int) -> None:
        if i == parts - 1:
            if left <= cap:
                out.append((tuple(cur + [left]), w * math.comb(cap, left)))
            return
        for x in range(min(cap, left) + 1):
            rec(i + 1, left - x, cur + [x], w * math.comb(cap, x))

    rec(0, k, [], 1)
    return out


def composition_tail(k: int, counts: list[int], cap: int = 5) -> dict:
    """观测到的「发散 run 在各变体上的分布」有多集中（**精确组合尾概率**）。

    统计量取 ``Σ k_i²``（集中度）。把 k 个发散 run 均匀随机地放进 6 个容量 5 的变体，
    枚举**全部**分布并按 ∏C(5,k_i) 加权，求和所有 ``Σk_i² ≥ 观测值`` 的概率。

    ⚠️ 输出里的 ``detect_threshold`` 才是「功率」那一条：它是**能被抓成 p<0.05 的最小
    集中度**。若它比观测值高很多，那么「不显著」只说明「没有极端集中」，
    **不能**推出「发散与变体无关」—— 这两句话差得很远，混起来就是过度解读。
    """
    obs = sum(c * c for c in counts)
    allw = _composition_weights(k, cap, len(counts))
    total = sum(w for _, w in allw)
    probs = [(c, w / total) for c, w in allw]
    tail = sum(q for c, q in probs if sum(x * x for x in c) >= obs)
    # 逐个集中度档次算尾概率，找出第一个 < 0.05 的档次 = 这个检验的能力边界
    levels = sorted({sum(x * x for x in c) for c, _ in probs})
    detect = next((lv for lv in levels if sum(q for c, q in probs
                                             if sum(x * x for x in c) >= lv) < 0.05), None)
    named = {}
    for name, spread in (("全在同一个变体", (k, 0, 0, 0, 0, 0)),
                         ("(5,3) 两个变体", (5, 3, 0, 0, 0, 0)),
                         ("(4,4) 两个变体", (4, 4, 0, 0, 0, 0)),
                         ("(4,1,1,1,1)", (4, 1, 1, 1, 1, 0)),
                         ("(3,3,2)", (3, 3, 2, 0, 0, 0)),
                         ("观测", tuple(counts))):
        if sum(spread) != k or max(spread) > cap or len(spread) != len(counts):
            continue
        q = sum(qq for c, qq in probs if tuple(c) == tuple(spread))
        if q:
            named[name] = {"spread": list(spread), "prob": q,
                           "p_tail": sum(qq for c, qq in probs
                                         if sum(x * x for x in c) >= sum(y * y for y in spread))}
    return {"k": k, "counts": counts, "sum_sq": obs, "n_distributions": len(allw),
            "p_exact": tail, "detect_threshold_sumsq": detect,
            "levels_sumsq": levels, "named_spreads": named,
            "detectable_patterns": sorted([(list(c), q) for c, q in probs if q < 0.05],
                                          key=lambda t: t[1])[:6]}


def window_correction(path: pathlib.Path | None) -> dict:
    """Table 15 的产物：把窗口项并入误差棒后每对还剩几个分得开。

    ``pilot-l-evalwindows.json`` 是用**末点**口径算的（同一 checkpoint 换 8 组
    验证窗口各算一次 BPB）。所以它给出的 ``t_with_window`` **只适用于末点**，
    不能搬到 ``best_val_bpb`` 上 —— 后者是 10 个评测点的最小值，窗口重抽对
    最小值的作用与对末点的作用不是同一个量。
    """
    if path is None or not path.is_file():
        return {"available": False, "path": str(path) if path else None}
    d = json.loads(path.read_text(encoding="utf-8"))
    tests = d.get("corrected_pair_tests") or {}
    rows = [dict(v, pair=k) for k, v in tests.items() if v.get("available")]
    rows.sort(key=lambda r: -abs(r["t_with_window"]))
    return {
        "available": bool(rows), "path": str(path),
        "sets": d.get("sets"), "windows": d.get("windows"),
        "key_applies_to": "val_bpb",
        "n_pairs": len(rows),
        "n_seed_only": sum(1 for r in rows if abs(r["t_seed_only"]) >= T_CRIT),
        "n_with_window": sum(1 for r in rows if abs(r["t_with_window"]) >= T_CRIT),
        "inflation_min": min((r["inflation"] for r in rows), default=float("nan")),
        "inflation_max": max((r["inflation"] for r in rows), default=float("nan")),
        "inflation_median": st.median([r["inflation"] for r in rows]) if rows else float("nan"),
        "rows": rows,
    }


def divergence_rows(groups: dict) -> list[dict]:
    """每个 (变体, seed) 的 best / 末点 / 涨幅 —— 并核 ``val_bpb_rising`` 的身份。

    ⚠️ ``val_bpb_rising`` 恒等于 ``gap > 1e-4``，而 gap ≥ 0 又是构造性的
    （best 是曲线的 min，末点在曲线里）。所以那个布尔量**不是**发散指示器；
    有信息量的是 gap 的**幅度**。这里把恒等式当场核一遍，核不过就抛。
    """
    out = []
    for v in sorted(groups):
        for r in groups[v]:
            best = float(r["best_val_bpb"])
            end = float(r["val_bpb"])
            gap = end - best
            rising = bool(r.get("val_bpb_rising"))
            if rising != (gap > RISING_TOL):
                raise AssertionError(
                    f"{v} seed={r['seed']}: val_bpb_rising={rising} 与 "
                    f"gap={gap:.6f} > {RISING_TOL} 不一致 —— 记账口径变了"
                )
            out.append({"variant": v, "seed": int(r["seed"]), "best": best,
                        "endpoint": end, "gap": gap, "rising": rising})
    return out


def divergence_by_variant(rows: list[dict], n_perm: int = 20000,
                          seed: int = 20261005) -> dict:
    """「晚期发散是否变体相关」的置换检验（**不用阈值**）。

    统计量取「各变体平均涨幅的**方差**」。零假设是「发散与变体无关」，
    即把 run 的幅度标签在变体间重新洗牌后该统计量同样容易达到。用置换而不是
    ANOVA：n 只有 3/变体，F 检验的正态假设站不住，而置换不需要任何分布假设。

    ⚠️ 这个统计量对「**分散**」敏感、对「集中」不敏感：观测到的 3 个大涨幅落在
    3 个不同变体里，与随机洗牌一样常见，因此 p 会很大。那不是「检验失败」，
    而正是结论本身 —— 见 :func:`divergence_by_run_label` 对同一问题的另一刀。
    """
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r["gap"])
    means = {v: st.fmean(g) for v, g in by.items()}

    def stat(assign: dict[str, list[float]]) -> float:
        return st.variance([st.fmean(g) for g in assign.values()])

    observed = stat(by)
    flat = [r["gap"] for r in rows]
    names = sorted(by)
    sizes = [len(by[v]) for v in names]
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        pool = flat[:]
        rng.shuffle(pool)
        it = iter(pool)
        assign = {v: [next(it) for _ in range(k)] for v, k in zip(names, sizes)}
        if stat(assign) >= observed - 1e-15:
            ge += 1
    n_div = sum(1 for r in rows if r["gap"] > DIVERGED_BPB)
    return {
        "per_variant_mean_gap": means,
        "per_variant_max_gap": {v: max(by[v]) for v in names},
        "statistic": "Var(每变体平均涨幅)",
        "observed": observed,
        "n_perm": n_perm,
        "p_perm": (ge + 1) / (n_perm + 1),
        "diverged_threshold_bpb": DIVERGED_BPB,
        "diverged_runs": {v: sum(1 for g in by[v] if g > DIVERGED_BPB) for v in names},
        "n_diverged_total": n_div,
        "n_runs": len(rows),
    }


def divergence_by_run_label(rows: list[dict], label_key: str, n_perm: int = 20000,
                            seed: int = 20261005) -> dict:
    """同一个置换检验，但按 **seed**（而不是变体）分组。

    为什么要多算这一刀：18 个 run 里涨幅 > 0.01 BPB 的有 5 个，其中 **3 个是 seed 0**、
    2 个是 seed 1、**0 个是 seed 2**。这个模式肉眼可见，若不检验就报，等于挑着看。
    统计量与变体那一刀相同（组均值的方差），零假设 =「涨幅与 seed 无关」。
    """
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault(str(r[label_key]), []).append(r["gap"])
    observed = st.variance([st.fmean(g) for g in by.values()])
    flat = [r["gap"] for r in rows]
    names = sorted(by)
    sizes = [len(by[v]) for v in names]
    rng = random.Random(seed + 1)
    ge = 0
    for _ in range(n_perm):
        pool = flat[:]
        rng.shuffle(pool)
        it = iter(pool)
        assign = {v: [next(it) for _ in range(k)] for v, k in zip(names, sizes)}
        if st.variance([st.fmean(g) for g in assign.values()]) >= observed - 1e-15:
            ge += 1
    return {"label": label_key, "statistic": "Var(每组平均涨幅)", "observed": observed,
            "n_perm": n_perm, "p_perm": (ge + 1) / (n_perm + 1),
            "groups": {v: {"n": len(by[v]), "mean_gap": st.fmean(by[v]),
                           "max_gap": max(by[v])} for v in names}}



def rho_s_to_l(s_groups: dict, l_groups: dict, key: str) -> dict:
    """S→L 的 Spearman ρ：变体**均值**的秩序在两个规模之间是否保持。

    只取两个规模**共有**的变体（S 的基线臂多一个 `subchar`/`entropybpe-16000`，
    拿它们去和 L 比是把不同臂混起来）。变体顺序按名字排序，两个列表同序。
    """
    common = sorted(set(s_groups) & set(l_groups))
    if len(common) < 3:
        return {"available": False, "n_variants": len(common)}
    ms = {v: st.fmean([float(r[key]) for r in s_groups[v]]) for v in common}
    ml = {v: st.fmean([float(r[key]) for r in l_groups[v]]) for v in common}
    order_s = sorted(common, key=lambda v: ms[v])
    order_l = sorted(common, key=lambda v: ml[v])
    return {"available": True, "key": key, "n_variants": len(common),
            "variants": common, "s_means": ms, "l_means": ml,
            "s_order": order_s, "l_order": order_l,
            "order_identical": order_s == order_l,
            "rho": spearman([ms[v] for v in common], [ml[v] for v in common])}


def _f(x, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, float) and x != x:
        return "NaN"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


def render(res: dict) -> str:
    L: list[str] = ["# L 档判决：末点 `val_bpb` vs `best_val_bpb` 并排复核", ""]
    src = res["meta"]
    L.append(f"- 结果文件：{'、'.join('`' + p + '`' for p in src['files'])}")
    L.append(f"- 去重后 {src['n_rows']} 个 run；跨文件重复 `run_id` {len(src['duplicate_run_ids'])} 个"
             f"（S 档 n=20 臂里 `pilot-s2` 重跑了 seed 0/1/2，见下）")
    L.append(f"- 判据：`research.pilot_analysis.pairwise_significance`，三态，`|t| ≥ {T_CRIT}`")
    L.append("")
    L.append("## 1 每变体矩（两个口径并排）")
    L.append("")
    L.append("| 变体 | n | 末点 mean | 末点 σ | best mean | best σ | σ 比（末点/best） | 末点 max−min |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for v in sorted(res["moments"]["val_bpb"]):
        a = res["moments"]["val_bpb"][v]
        b = res["moments"]["best_val_bpb"][v]
        ratio = a["sigma"] / b["sigma"] if b["sigma"] else float("nan")
        L.append(f"| `{v}` | {a['n']} | {_f(a['mean'])} | {_f(a['sigma'])} | "
                 f"{_f(b['mean'])} | {_f(b['sigma'])} | {ratio:.2f}× | {_f(a['spread'])} |")
    L.append("")
    for key in KEYS:
        t = res["pairs"][key]
        pb = res["pairs_bonferroni"][key]
        L.append(f"## 2{'a' if key == 'val_bpb' else 'b'} 15 对配对检验 —— {KEY_LABEL[key]}")
        L.append("")
        L.append(f"**`|t| ≥ {T_CRIT}` 口径：可分 {t['n_separable']}/{t['n_pairs']}**，"
                 f"并列 {t['n_tied']}，无法判定 {t['n_undecidable']}。  ")
        L.append(f"**Bonferroni（α = 0.05/{t['n_pairs']} = "
                 f"{_f(pb['alpha_bonferroni'], 5)}）：可分 {pb['n_sep_bonferroni']}"
                 f"/{t['n_pairs']}**"
                 + (f"（退化对比 {pb['n_degenerate']}，零方差 {pb['n_zero_var']}）"
                    if pb.get("n_degenerate") or pb.get("n_zero_var") else ""))
        L.append("")
        L.append("| 配对 | Δ | \\|t\\| | df | p | \\|t\\|≥3.0 | Bonferroni |")
        L.append("|---|---:|---:|---:|---:|:---:|:---:|")
        pbmap = {(r["a"], r["b"]): r for r in pb["rows"]}
        for r in sorted(t["pairs"], key=lambda r: -(r["t"] if r["decidable"] else -1)):
            e = pbmap.get((r["a"], r["b"]), {})
            bon = e.get("bonferroni")
            L.append(f"| `{r['a']}` vs `{r['b']}` | {r['delta']:+.4f} | {_f(r['t'], 2)} | "
                     f"{_f(e.get('df'), 1)} | {_f(e.get('p'), 4)} | "
                     f"{'是' if r['verdict'] == '可分' else ('—' if r['verdict'] == '无法判定' else '否')} | "
                     f"{'**是**' if bon else ('—' if bon is None else '否')} |")
        L.append("")
        kn = res["knife"][key]
        if kn:
            L.append(f"⚠️ **刀刃对**（|t| ∈ [{KNIFE_LO}, {KNIFE_HI}]，共 {len(kn)} 对）—— "
                     f"它们对口径/样本极敏感，谁都不该拿它们单独下结论："
                     + "、".join(f"`{r['a']}` vs `{r['b']}`（t={r['t']:.2f}）" for r in kn))
        else:
            L.append(f"（没有 |t| ∈ [{KNIFE_LO}, {KNIFE_HI}] 的配对）")
        L.append("")
    L.append(f"## 3 发散率与**两版**（含 / 不含发散 run）—— 预注册阈值 {DIVERGED_BPB} BPB")
    L.append("")
    d = res["divergence"]
    L.append(f"30 个 run（本例 {d['n_runs']} 个）里：**gap > 0 的 "
             f"{sum(1 for r in res['divergence_rows'] if r['gap'] > 0)} 个**，"
             f"**gap > {DIVERGED_BPB} 的 {d['n_diverged_total']} 个**，"
             f"gap ≥ 0.15 的 {sum(1 for r in res['divergence_rows'] if r['gap'] >= 0.15)} 个。")
    L.append("")
    L.append("| 口径 | 阈值 | 版 | 每变体 n | 每变体 σ | \\|t\\|≥3.0 可分 | Bonferroni 可分 |")
    L.append("|---|---:|---|---|---|---:|---:|")
    for key in KEYS:
        for th, block in res["two_versions"][key].items():
            for tag in ("含发散 run", "不含发散 run"):
                ver = block["versions"].get(tag) or {}
                if not ver.get("available"):
                    L.append(f"| {KEY_LABEL[key]} | >{th} | {tag} | "
                             f"{ver.get('n_per_variant')} | — | — | — |")
                    continue
                sig = "、".join(f"{v} {_f(m['sigma'])}"
                                for v, m in sorted(ver["moments"].items()))
                ns = "、".join(f"{v} {m['n']}" for v, m in sorted(ver["moments"].items()))
                L.append(f"| {KEY_LABEL[key]} | >{th} | {tag} | {ns} | {sig} | "
                         f"**{ver['n_separable']}/15** | {ver['n_separable_bonferroni']}/15 |")
    L.append("")
    L.append("⚠️ **两版都要报**：S 档那次的教训是 σ 被低估 ⇒ 两个「可分」是假的；"
             "而删掉发散 run 会制造**反方向**的错（σ 被人为压小、可分对数被推高）。"
             "只报一版，无论哪一版，都是在替读者选结论。")
    L.append("")
    for key in KEYS:
        th = str(DIVERGED_BPB)
        block = res["two_versions"][key][th]
        if block["n_dropped"]:
            L.append(f"- {KEY_LABEL[key]}：主阈值剔除 {block['n_dropped']} 个 —— "
                     + "、".join(f"`{r['variant']}` s{r['seed']}（{r['gap']:+.4f}）"
                                 for r in block["dropped"]))
    L.append("")
    w = res["window"]
    L.append("## 3 末点口径加上窗口项（Table 15）")
    L.append("")
    if w.get("available"):
        L.append(f"`{w['path']}`：{w['sets']} 组 × {w['windows']} 窗口。"
                 f"只对种子求方差 **{w['n_seed_only']}/{w['n_pairs']}** 可分；"
                 f"并入窗口项后 **{w['n_with_window']}/{w['n_pairs']}**。"
                 f"误差棒膨胀 {_f(w['inflation_min'], 2)}–{_f(w['inflation_max'], 2)}×"
                 f"（中位 {_f(w['inflation_median'], 2)}×）。")
        L.append("")
        L.append("⚠️ 该产物按 **末点** 口径算；`best_val_bpb` 是 10 个评测点的最小值，"
                 "窗口重抽对最小值的作用与对末点不同，**这个修正不能搬过去**。")
    else:
        L.append("（没有窗口方差产物，Table 15 那一节跳过）")
    L.append("")
    L.append("## 4 S→L 的 Spearman ρ")
    L.append("")
    L.append("| S 档臂 | 口径 | ρ | 排序逐位相同 |")
    L.append("|---|---|---:|---|")
    for name, r in res["rho"].items():
        if not r.get("available"):
            L.append(f"| {name} | — | — | 变体不足（{r.get('n_variants')}） |")
            continue
        L.append(f"| {name} | {KEY_LABEL[r['key']]} | **{r['rho']:.3f}** | "
                 f"{'是' if r['order_identical'] else '否'} |")
    L.append("")
    for name, r in res["rho"].items():
        if r.get("available"):
            L.append(f"- **{name}** S 序：{' < '.join(r['s_order'])}")
            L.append(f"  L 序：{' < '.join(r['l_order'])}")
    L.append("")
    d = res["divergence"]
    L.append("## 5 晚期发散：每变体每 seed 的 (best, 末点, 涨幅)")
    L.append("")
    L.append("| 变体 | seed | best_val_bpb | 末点 val_bpb | 涨幅 | val_bpb_rising |")
    L.append("|---|---:|---:|---:|---:|:---:|")
    for r in sorted(res["divergence_rows"], key=lambda r: (-r["gap"], r["variant"])):
        L.append(f"| `{r['variant']}` | {r['seed']} | {_f(r['best'])} | {_f(r['endpoint'])} | "
                 f"{r['gap']:+.4f} | {'是' if r['rising'] else '否'} |")
    L.append("")
    L.append(f"**发散是否变体相关**（置换检验，统计量 {d['statistic']}）："
             f"观测 {_f(d['observed'], 6)}，p = **{_f(d['p_perm'], 4)}**"
             f"（{d['n_perm']} 次置换）。")
    L.append("")
    L.append(f"描述性分档（涨幅 > {d['diverged_threshold_bpb']} BPB，只作展示、不进检验）："
             f"{d['n_diverged_total']}/{d['n_runs']} 个 run —— "
             + "，".join(f"`{v}` {k}/{sum(1 for r in res['divergence_rows'] if r['variant'] == v)}"
                         for v, k in d["diverged_runs"].items()))
    L.append("")
    L.append("| 变体 | 平均涨幅 | 最大涨幅 |")
    L.append("|---|---:|---:|")
    for v in sorted(d["per_variant_mean_gap"]):
        L.append(f"| `{v}` | {d['per_variant_mean_gap'][v]:+.4f} | "
                 f"{d['per_variant_max_gap'][v]:+.4f} |")
    L.append("")
    s = res.get("divergence_by_seed")
    if s:
        L.append(f"**按 seed 分组**（统计量 {s['statistic']}）：观测 {_f(s['observed'], 6)}，"
                 f"p = **{_f(s['p_perm'], 4)}**。多数大涨幅落在 seed 0 —— 这一刀就是为它做的，"
                 f"若报变体那一刀而不报这一刀，等于挑着看。")
        L.append("")
        L.append("| seed | n | 平均涨幅 | 最大涨幅 |")
        L.append("|---:|---:|---:|---:|")
        for v in sorted(s["groups"], key=lambda x: int(x)):
            g = s["groups"][v]
            L.append(f"| {v} | {g['n']} | {g['mean_gap']:+.4f} | {g['max_gap']:+.4f} |")
        L.append("")
    c = res.get("concentration")
    if c:
        L.append("### 功率：发散 run 在变体上的分布有多集中（精确组合尾概率）")
        L.append("")
        L.append(f"k = {c['k']} 个发散 run 分到 6 个容量 5 的变体，共 {c['n_distributions']} "
                 f"种分布。观测分布 {c['counts']}（Σk² = {c['sum_sq']}），"
                 f"**p_exact = {_f(c['p_exact'], 4)}**。")
        L.append("")
        L.append("| 假设的分布 | Σk² | 该分布的概率 | 尾概率 p |")
        L.append("|---|---:|---:|---:|")
        for name, v in c["named_spreads"].items():
            ss = sum(x * x for x in v["spread"])
            L.append(f"| {name} {v['spread'] if name == '观测' else ''} | {ss} | "
                     f"{_f(v['prob'], 6)} | {_f(v['p_tail'], 4)} |")
        L.append("")
        dt = c.get("detect_threshold_sumsq")
        if dt is None:
            L.append("⚠️ **这个检验在 k=8 时抓不住任何分布** —— 连「8 个全在同一个变体」"
                     "都达不到 p<0.05，所以「不显著」在这里**完全不含信息**。")
        else:
            L.append(f"⚠️ **能力边界：只有 Σk² ≥ {dt} 的分布才抓得住**（那一档的尾概率 < 0.05）。"
                     f"观测 Σk² = {c['sum_sq']} ⇒ 本检验只对**极端集中**有功率。")
            L.append("")
            L.append("所以这里的「不显著」只能读成**没有极端集中**，"
                     "**不能**读成「发散与变体无关」 —— 中等程度的变体相关（比如某两三个"
                     "变体各占两三个）在这个 n 下本来就看不出来。")
        L.append("")
    rr = res.get("run_to_run")
    po = res.get("probe_own") or {}
    pc = res.get("probe_crossed") or {}
    consts = [("本臂自身的窗口重复", po), ("借 S 档 `pilot-winrep` 当窗口臂", pc)]
    if any(c.get("available") for _, c in consts):
        L.append("### 探针侧的可分对数（**与 BPB 侧不是同一个量**，别把两个「3/15」混起来）")
        L.append("")
        L.append("判据 `pilot_analysis.combined_pairwise_test`（种子项 ⊕ 窗口项，平方相加）。"
                 "⚠️ **探针侧有两条构造，数不相等 —— 引用时必须写明用的是哪一条：**")
        L.append("")
        L.append("| 探针侧构造 | 窗口项来源 | 稀有−常见（自由组合） | 稀有−常见（固定搭配） | 是「同一批权重」吗 |")
        L.append("|---|---|---:|---:|---|")
        for name, c in consts:
            if not c.get("available"):
                continue
            g = {("free" if "free" in k else "bound"): v for k, v in c["probes"].items()}
            note = ("**是** —— 种子项与窗口项都来自 L 档"
                    if c is po else "否 —— Δ 与窗口项都是 S 档的效应量")
            L.append(f"| {name} | {c['path']} | **{g['free']['n_sep']}/{g['free']['n']}** | "
                     f"**{g['bound']['n_sep']}/{g['bound']['n']}** | {note} |")
        L.append("")
        L.append("| 探针侧构造 | 交叉组 | 分开 | 最分不开的一对（t 最小） | 窗口项占误差棒比 |")
        L.append("|---|---|---:|---|---:|")
        for name, c in consts:
            if not c.get("available"):
                continue
            for _, d in c["probes"].items():
                r0 = d["rows"][-1] if d["rows"] else {}
                L.append(f"| {name} | {d['label']} | **{d['n_sep']}/{d['n']}** | "
                         f"`{r0.get('a')}` vs `{r0.get('b')}`（t={_f(r0.get('t'), 2)}，"
                         f"窗口独占 t={_f(r0.get('t_if_only_grid'), 2)}） | "
                         f"{_f((r0.get('grid_share') or 0) * 100, 0)}% |")
        L.append("")
        L.append("`tables.md` 的「BPB pairwise separability at L」是上面的 **BPB 侧**"
                 "（n=5 下 0/15；n=3 时是 3/15）；`pilot-l-analysis.md` 的"
                 "「稀有−常见（自由组合）分开 3/15」是**探针侧**（n=3 主臂 + 本臂窗口重复）。"
                 "两个数长得一样、指的是不同的东西。")
        L.append("")
    if rr and rr.get("available"):
        L.append("### ⚠️ 限定：同 seed 不是确定复现（run-to-run 噪声与跨 seed 散布同量级）")
        L.append("")
        L.append(f"`{rr['a']}` 与 `{rr['b']}` 是**同配置、同 seed** 的两次独立训练"
                 f"（匹配 {rr['n_pairs']} 个 (变体, seed) 格）。逐格 |Δ 末点 val_bpb|："
                 f"均 **{_f(rr['mean_abs_delta'])}**、中位 {_f(rr['median_abs_delta'])}、"
                 f"max **{_f(rr['max_abs_delta'])}**。")
        L.append("")
        L.append(f"而同一批数据里**跨 seed** 的 σ 量级是 {_f(rr['cross_seed_sigma_scale'])}。"
                 f"⇒ 两者**同量级**：所谓「seed-to-seed σ」里混着「run-to-run 噪声」，"
                 f"而 n 太小分不开这两项。")
        L.append("")
        L.append(f"⚠️ 而且**不是后期才散**：第一个评测点（step {rr['early_step']}）逐格 |Δ| "
                 f"就已经是均 **{_f(rr['early_mean_abs_delta'])}**、max "
                 f"**{_f(rr['early_max_abs_delta'])}** —— 与末点同一量级。"
                 f"所以这不是「晚期发散」，是**从训练早期就存在的 run-to-run 差异**，"
                 f"两项叠在一起，本设计无法分离。")
        L.append("")
        L.append("| 评测点 | 同 seed 重跑 \\|Δ\\| 均值 | max |")
        L.append("|---:|---:|---:|")
        for e in rr.get("by_eval_point") or []:
            L.append(f"| step {e['step']} | {_f(e['mean_abs_delta'])} | {_f(e['max_abs_delta'])} |")
        L.append(f"| **末点** | {_f(rr['mean_abs_delta'])} | {_f(rr['max_abs_delta'])} |")
        L.append("")
        L.append("")
        L.append("⚠️ **凡误差棒或效应量与 0.03–0.08 BPB 同量级的结论，都必须披露这一点** ——"
                 "它直接决定 L 档那 15 对判词最多能说到多硬（说到「分不开」是稳的，"
                 "说到「分得开」不稳）。")
        L.append("")
        L.append("| 变体 | seed | A 末点 | B 末点 | Δ | 同变体跨 seed σ(A) |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for r in rr["rows"]:
            L.append(f"| `{r['variant']}` | {r['seed']} | {_f(r['a'])} | {_f(r['b'])} | "
                     f"{r['delta']:+.4f} | {_f(r.get('cross_seed_sigma'))} |")
        L.append("")
    return "\n".join(L) + "\n"


def _probe_counts(ct: dict, source: str) -> dict:
    """把 ``combined_pairwise_test`` 的结果压成产物形状。

    ⚠️ 两条探针侧构造共用这一个出口：各写一份的话，改了其中一条的字段而忘了
    另一条，产物里就会出现两个长得一样、结构不同的键。
    """
    if not ct.get("available"):
        return {"available": False, "reason": ct.get("reason")}
    out = {"available": True, "path": source, "probes": {}}
    for base, d in ct["probes"].items():
        rows = [{"a": r["a"], "b": r["b"], "delta": r["delta"], "t": r["t"],
                 "separated": r["separated"], "grid_share": r["grid_share"],
                 "t_if_only_grid": r["t_if_only_grid"]} for r in d["rows"]]
        out["probes"][base] = {"label": d["label"], "n_sep": d["n_sep"], "n": d["n"],
                               "rows": sorted(rows, key=lambda r: -r["t"])}
    return out


def probe_crossed(l_groups: dict, winrep_path: pathlib.Path | None) -> dict:
    """**探针侧**的可分对数 —— 与 BPB 侧是两回事，别把两个「3/15」混起来。

    判据复用 ``pilot_analysis.combined_pairwise_test``（种子项 ⊕ 窗口项，平方相加），
    它吃的是主臂的 ``probe_gaps``。⚠️ 这一节给的是**交叉组探针**的分开对数，
    而正文 `tables.md` 的「BPB pairwise separability at L」是 **BPB** 侧的；
    `pilot-l-analysis.md` 里另有「稀有−常见（自由组合）分开 3/15」也是探针侧。
    两个 3/15 长得一样、指的是不同的东西 —— 报出来是为了不再被混读。

    本条借的是 **S 档** ``pilot-winrep`` 当窗口臂：Δ 与窗口项都是 S 档的效应量，
    所以它**不是**「同一批权重上」量到的数，见 :func:`probe_own_windows`。
    """
    if winrep_path is None or not winrep_path.is_file():
        return {"available": False}
    from research.pilot_analysis import combined_pairwise_test
    wr, _ = load_merged([winrep_path])
    return _probe_counts(combined_pairwise_test(l_groups, wr), str(winrep_path))


def probe_own_windows(l_groups: dict) -> dict:
    """**本臂自身**的窗口重复当窗口项 —— 与借 S 档 winrep 那条并列，且数不相等。

    ⚠️ n=5 实测两条构造给出 **7/15、3/15**（本条）与 **4/15、7/15**（借 S 档），
    而只有本条的种子项与窗口项都来自 L 档权重。把借 S 档那条当成本条的更新
    （「加固后 4/15 / 7/15」），就又是一次「数字是真的、臂是错的」——
    所以两条都落盘、并在 md 里写明谁是谁。
    """
    from research.pilot_analysis import combined_pairwise_test
    return _probe_counts(combined_pairwise_test(l_groups, l_groups),
                         "本臂自身的 `probe_window_reps`")


def run_to_run_noise(a_path: pathlib.Path, b_path: pathlib.Path) -> dict:
    """**同配置、同 seed** 的两次独立训练，逐 ``(变体, seed)`` 格比末点 BPB。

    为什么必须量这一项：``σ`` 一直被当成「种子方差」，但两次同 seed 的重跑本来就可能
    给出不同的数（kernel 的归约顺序、显存布局等不保证逐位可复现）。若那一项与跨 seed
    的散布同量级，那么「seed-to-seed σ」里混着「run-to-run 噪声」，而 n 小的时候
    两者分不开 —— 于是所有与它同量级的判词都要降级。

    ⚠️ 两份文件必须**分开**读：``run_id = sha1(配罅 + seed)``，同配置同 seed 的两次重跑
    run_id 相同，一起读会被去重掉一格（那正好就是要量的东西）。
    """
    ga, _ = load_merged([a_path])
    gb, _ = load_merged([b_path])
    rows = []
    sigmas = []
    for v in sorted(set(ga) & set(gb)):
        ma = {int(r["seed"]): r for r in ga[v]}
        mb = {int(r["seed"]): r for r in gb[v]}
        sig = st.stdev([float(r["val_bpb"]) for r in ga[v]]) if len(ga[v]) > 1 else float("nan")
        if sig == sig:
            sigmas.append(sig)
        for s in sorted(set(ma) & set(mb)):
            ca = ma[s].get("curve") or []
            cb = mb[s].get("curve") or []
            early = abs(float(cb[0][1]) - float(ca[0][1])) if ca and cb else None
            rows.append({"variant": v, "seed": s,
                         "a": float(ma[s]["val_bpb"]), "b": float(mb[s]["val_bpb"]),
                         "delta": float(mb[s]["val_bpb"]) - float(ma[s]["val_bpb"]),
                         "first_eval_step": int(ca[0][0]) if ca else None,
                         "early_abs_delta": early,
                         "curves": [{"step": int(a[0]), "a": float(a[1]), "b": float(b[1])}
                                    for a, b in zip(ca, cb)],
                         "cross_seed_sigma": sig})
    if not rows:
        return {"available": False, "a": str(a_path), "b": str(b_path)}
    d = [abs(r["delta"]) for r in rows]
    e = [r["early_abs_delta"] for r in rows if r["early_abs_delta"] is not None]
    # 逐评测点的同 seed 差：用来说明「不是后期才散」，而是从早期就分岔
    n_pts = min((len(r["curves"]) for r in rows), default=0)
    by_point = []
    for i in range(min(3, n_pts)):
        dd = [abs(r["curves"][i]["b"] - r["curves"][i]["a"]) for r in rows]
        by_point.append({"step": rows[0]["curves"][i]["step"], "mean_abs_delta": st.fmean(dd),
                         "max_abs_delta": max(dd)})
    return {"available": True, "a": str(a_path), "b": str(b_path), "rows": rows,
            "n_pairs": len(rows), "mean_abs_delta": st.fmean(d), "median_abs_delta": st.median(d),
            "max_abs_delta": max(d),
            "early_step": rows[0]["first_eval_step"],
            "early_mean_abs_delta": st.fmean(e) if e else float("nan"),
            "early_max_abs_delta": max(e) if e else float("nan"),
            "by_eval_point": by_point,
            "cross_seed_sigma_scale": st.median(sigmas) if sigmas else float("nan"),
            "cross_seed_sigma_max": max(sigmas) if sigmas else float("nan")}


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="L 档两个口径（末点 / best）并排复核")
    p.add_argument("--results", action="append", required=True,
                   help="L 档结果 JSONL（可重复；按 run_id 去重）")
    p.add_argument("--evalwin", default=None, help="pilot-l-evalwindows.json")
    p.add_argument("--s-results", action="append", default=[],
                   help="S 档结果 JSONL（可重复），用于 S→L 的 ρ")
    p.add_argument("--s-name", default="S 档（合并臂）", help="ρ 表里的臂名")
    p.add_argument("--rerun-a", default=None,
                   help="同配置同 seed 的第一次训练（量 run-to-run 噪声）")
    p.add_argument("--rerun-b", default=None,
                   help="同配置同 seed 的第二次训练（与 --rerun-a 配对）")
    p.add_argument("--winrep", default=None,
                   help="窗口重复臂（pilot-winrep.jsonl），用于探针侧可分对数")
    p.add_argument("--n-perm", type=int, default=20000)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md", default=None)
    a = p.parse_args()

    l_groups, l_meta = load_merged([pathlib.Path(x) for x in a.results])
    res: dict = {"meta": l_meta, "keys": list(KEYS), "t_crit": T_CRIT,
                 "moments": {}, "pairs": {}, "rho": {}, "knife": {},
                 "pairs_bonferroni": {}, "two_versions": {},
                 "diverged_threshold": DIVERGED_BPB,
                 "diverged_sensitivity": list(DIVERGED_SENSITIVITY)}
    for key in KEYS:
        res["moments"][key] = moments(l_groups, key)
        res["pairs"][key] = pair_table(l_groups, key)
        res["pairs_bonferroni"][key] = pairs_bonferroni(l_groups, key)
        res["knife"][key] = knife_edge(res["pairs"][key]["pairs"])
        res["two_versions"][key] = {
            str(t): two_versions(l_groups, key, t) for t in DIVERGED_SENSITIVITY}
    res["window"] = window_correction(pathlib.Path(a.evalwin) if a.evalwin else None)
    res["divergence_rows"] = divergence_rows(l_groups)
    res["divergence"] = divergence_by_variant(res["divergence_rows"], n_perm=a.n_perm)
    res["divergence_by_seed"] = divergence_by_run_label(
        res["divergence_rows"], "seed", n_perm=a.n_perm)
    # 发散 run 在变体上的**分布**有多集中：精确组合尾概率 + 本来抓得住的分布形态
    counts = [int(c) for c in res["divergence"]["diverged_runs"].values()]
    res["concentration"] = composition_tail(sum(counts), counts)
    if a.rerun_a and a.rerun_b:
        res["run_to_run"] = run_to_run_noise(pathlib.Path(a.rerun_a), pathlib.Path(a.rerun_b))
    res["probe_own"] = probe_own_windows(l_groups)
    res["probe_crossed"] = probe_crossed(
        l_groups, pathlib.Path(a.winrep) if a.winrep else None)

    if a.s_results:
        spaths = [pathlib.Path(x) for x in a.s_results]
        s_groups, s_meta = load_merged(spaths)
        res["s_meta"] = s_meta
        for key in KEYS:
            res["rho"][f"{a.s_name} · {key}"] = rho_s_to_l(s_groups, l_groups, key)
        # 去掉重跑臂再算一遍：pilot-s2 重跑了 seed 0/1/2，会高估「独立样本数」
        no_rep = [x for x in spaths if "pilot-s2" not in x.name]
        if len(no_rep) != len(spaths):
            s2_groups, _ = load_merged(no_rep)
            for key in KEYS:
                res["rho"][f"{a.s_name}（去掉重跑臂 pilot-s2） · {key}"] = \
                    rho_s_to_l(s2_groups, l_groups, key)
    md = render(res)
    pathlib.Path(a.out_json).write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    if a.out_md:
        pathlib.Path(a.out_md).write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
