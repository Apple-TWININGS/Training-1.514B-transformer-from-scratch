"""``research/pilot_analysis.py`` —— 把 pilot 判决拆开审视。

为什么需要它
------------
``aggregate.pilot_verdict`` 给出一个 Spearman ρ，而**整个项目的方向就压在那一个数上**。
但实测（pilot-s，2026-10-01，A800，18 个 run）表明那个数对分析选择极其敏感：

    rare_bound_minus_common_bound 的 ρ
        原始差                     +0.943   → 看起来「主张已死」
        扣掉字节密度假象            +0.257   → 几乎无关
        除以整体 BPB                +0.029   → 完全无关
        去掉 byte 这个点            +0.900   → 又回来了

四个数、四个结论，而它们全都「站得住」。所以判决不能只看一个 ρ。

本模块把三个诊断做成可复算的 —— 它们在 pilot-s 上都**改变了结论**：

1. **收敛诊断**：朴素判据（末端降幅 ÷ 全程均降）测的是 LR 调度而不是收敛。
   `min_lr_ratio=0.1` 让末段学习率只有峰值的 1/10，降幅本来就小。
   实测：按朴素判据六个分词器全部「接近收敛」；按 **LR 归一化**则是全部「仍在学习」。
2. **显著性**：3 个 seed 下，中间三位（char / bpe-4000 / bpe-8000）互相的
   Welch t 只有 1.1–1.8，落在噪声里。在噪声排名上算 ρ 没有意义。
3. **字节密度混淆**：这是最要命的一条。BPB 可展开为

       BPB = (nats/token ÷ ln2) × (tokens ÷ byte)

   第二项随**组**和**分词器**都变，于是「组间 BPB 差」里混进一个纯度量项。
   它只由分词器决定、**不需要训练任何模型就能算**。实测占比：
   byte 0%、char 2–16%、**BPE 133–192%** —— 也就是说 BPE 上量到的「组间差」
   比纯假象还小。跨分词器比这个差，本身就不干净。

用法::

    python -m research.pilot_analysis --results research/results/pilot-s.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research.aggregate import spearman  # noqa: E402
from research.jsonl import describe_bad, read_jsonl  # noqa: E402
from research.runner import (  # noqa: E402
    CONTROL_GAP_KEYS,
    CROSSED_GAP_KEYS,
    GAP_LABELS,
    GAP_PAIRS,
    lr_at,
)
from console_utf8 import enable_utf8_output

LN2 = math.log(2.0)


# ---------------------------------------------------------------------------
# 装载
# ---------------------------------------------------------------------------
def load_groups(path: Path) -> dict[str, list[dict]]:
    """``{变体名: [该变体各 seed 的记录]}``。坏行跳过并报到 stderr。

    ⚠️ **按 run_id 去重**，并且**大声报告**去掉了多少行。

    为什么必须去重：`run_id` 相同就是**同一个 run**。多卡运行时若有分片重启，
    两个进程可能各自认领同一个 run、各 append 一行（分片切片的确定性修复见
    `research/sweep.py`，但那只堵住了已知的那条路）。重复行不会被任何下游检查
    发现 —— 它只是让 `variant_mean` 把那个 run 算两遍，把均值**悄悄**拉偏。

    为什么是「报告」而不是「静默去重」：静默去重会把一个真实的调度错误
    藏起来，而那正是需要被看见的东西。这里打一行 stderr，让读日志的人知道。
    """
    rows, report = read_jsonl(path, require=("run_id", "val_bpb"))
    describe_bad(report)

    seen: dict[str, int] = {}
    kept: list[dict] = []
    dups = 0
    for r in rows:
        rid = str(r.get("run_id"))
        if rid in seen:
            dups += 1
            continue
        seen[rid] = len(kept)
        kept.append(r)
    if dups:
        print(f"[load_groups] ⚠️ {path.name}：发现 {dups} 行重复 run_id 并已去重 —— "
              f"这说明有多个进程跑过同一个 run（分片重启？），"
              f"去重前的均值是被污染的。", file=sys.stderr)

    groups: dict[str, list[dict]] = {}
    for r in kept:
        groups.setdefault(str(r.get("variant", "?")), []).append(r)
    if not groups:
        raise SystemExit(f"{path} 里没有可用记录")
    return groups


def variant_mean(groups: dict, key: str) -> dict[str, float]:
    return {v: statistics.fmean(float(r[key]) for r in rs) for v, rs in groups.items()}


def _curve(row: dict, key: str) -> list[float]:
    return [float(x[1]) for x in (row.get(key) or [])]


def mean_curve(groups: dict, key: str = "curve") -> dict[str, list[float]]:
    """跨 seed 取逐点均值。要求同一变体内各 run 的评测点数量一致。"""
    out: dict[str, list[float]] = {}
    for v, rs in groups.items():
        lens = {len(_curve(r, key)) for r in rs}
        if len(lens) != 1 or 0 in lens:
            raise ValueError(f"{v}: 各 run 的 {key} 长度不一致 {lens}，无法逐点平均")
        n = lens.pop()
        out[v] = [statistics.fmean(_curve(r, key)[i] for r in rs) for i in range(n)]
    return out


# ---------------------------------------------------------------------------
# 1. 收敛诊断（LR 归一化）
# ---------------------------------------------------------------------------
def lr_at_evals(row: dict) -> list[float]:
    """每个评测点上的学习率。

    直接复用 ``runner.lr_at`` —— 另写一份调度必然与训练时的实现分叉，
    而「用错了 LR 曲线」会让整个收敛诊断得出相反结论（见模块 docstring）。
    """
    t = row["config"]["train"]
    return [
        lr_at(int(step), float(t["lr"]), int(t["warmup_steps"]),
              int(t["steps"]), float(t.get("min_lr_ratio", 0.1)))
        for step, _ in (row.get("curve") or [])
    ]


def normalized_drops(curve: list[float], lrs: list[float]) -> list[float]:
    """逐区间降幅 ÷ 该区间的平均 LR —— 即「单位学习率换来多少下降」。

    降幅本身就是 LR 的函数，不归一化就分不清「收敛」与「LR 变小」。
    """
    if len(curve) != len(lrs) or len(curve) < 2:
        raise ValueError("curve 与 lrs 长度需一致且 ≥ 2")
    out = []
    for i in range(1, len(curve)):
        drop = curve[i - 1] - curve[i]
        avg_lr = (lrs[i - 1] + lrs[i]) / 2
        out.append(drop / avg_lr if avg_lr else float("nan"))
    return out


def convergence_report(groups: dict) -> list[dict]:
    """每个变体的收敛诊断。返回列表，元素含朴素判据与 LR 归一化判据的对照。"""
    curves = mean_curve(groups, "curve")
    out = []
    for v, rs in sorted(groups.items()):
        c = curves[v]
        lrs = lr_at_evals(rs[0])
        norm = normalized_drops(c, lrs)
        naive_ratio = ((c[-1] - c[-2]) / ((c[0] - c[-1]) / (len(c) - 1))
                       if c[0] != c[-1] else float("nan"))
        norm_ratio = norm[-1] / norm[0] if norm and norm[0] else float("nan")
        out.append({
            "variant": v,
            "start": c[0],
            "end": c[-1],
            "naive_ratio": naive_ratio,
            "norm_ratio": norm_ratio,
            "norm_drops": norm,
            "lrs": lrs,
            # 判定以归一化后的为准
            "converged": abs(norm_ratio) < 0.35,
        })
    return out


# ---------------------------------------------------------------------------
# 2. 显著性
# ---------------------------------------------------------------------------
def welch(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Welch t 检验。返回 ``(t 的绝对值, 均值差, 合并标准误)``。

    不引入 scipy：本项目只用到这一个统计量，而 scipy 是个重依赖
    （``aggregate.spearman`` 出于同样的理由手写）。

    ⚠️ 任一组的样本数 < 2 时 ``t`` 与 ``se`` 是 **NaN** —— 方差无从估计。
    那是**算不出来**，不是「差异为零」。``均值差`` 只要两组都非空就照常给出，
    因为单样本的均值差仍然是有信息量的。
    """
    if not a or not b:
        return float("nan"), float("nan"), float("nan")
    delta = statistics.fmean(a) - statistics.fmean(b)
    if len(a) < 2 or len(b) < 2:
        return float("nan"), delta, float("nan")
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return float("inf"), delta, 0.0
    return abs(delta) / se, delta, se


def pairwise_significance(groups: dict, key: str = "val_bpb") -> list[dict]:
    """所有两两对比，按 |t| 降序，**无法判定的排在最后**。

    ⚠️ 判定是**三态，不是两态**。每组只有 1 个 run 时 Welch t 是 NaN，
    而 ``NaN >= 3.0`` 在 Python 里求值为 ``False`` —— 若不单独处理，
    「t 算不出来」会被静默报成「**噪声内**」。那是把**无法判定**伪装成
    **已判定为无差异**，比不报还坏。所以 ``significant`` 在无法判定时是
    ``None`` 而不是 ``False``，调用方必须显式分开处理。

    ``decidable`` 明确给出该对比能否判决；``n_a`` / ``n_b`` 是两组的 run 数。
    """
    names = sorted(groups)
    vals = {v: [float(r[key]) for r in groups[v]] for v in names}
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            t, delta, se = welch(vals[a], vals[b])
            decidable = not math.isnan(t)
            out.append({
                "a": a, "b": b, "t": t, "delta": delta, "se": se,
                "n_a": len(vals[a]), "n_b": len(vals[b]),
                "decidable": decidable,
                "significant": (t >= 3.0) if decidable else None,
            })
    # NaN 参与比较会让排序结果毫无意义（NaN 与任何数的比较都是 False），
    # 所以先按「能否判决」分组，再在组内按 |t| 排。
    return sorted(out, key=lambda d: (not d["decidable"],
                                      -d["t"] if d["decidable"] else 0.0))


# ---------------------------------------------------------------------------
# 3. 字节密度混淆
# ---------------------------------------------------------------------------
def density_gap(row: dict, key: str) -> float:
    """两组之间的 token 密度差 Δ(tokens/byte)。

    **只由分词器决定，不需要模型** —— 这正是它危险的地方：
    它会被原封不动地加进「组间 BPB 差」里，而大小随分词器家族差两个数量级。
    """
    a, b = GAP_PAIRS[key]
    pb = row["probe_bpb"]
    return (pb[a]["n_tokens"] / pb[a]["n_bytes"]
            - pb[b]["n_tokens"] / pb[b]["n_bytes"])


def floor_gap(row: dict, key: str) -> float:
    """纯度量假象的幅度：``log2(V) × Δ(tokens/byte)``。

    推导：BPB = (nats/token ÷ ln2) × (tokens/byte)。假想一个**均匀模型**
    （每 token 概率 1/V），则 nats/token ≡ ln(V) 对**所有组相同**，
    于是它给出的组间差全部来自第二项 —— 这就是纯假象的上界。

    ⚠️ 局限：真实模型各组的 nats/token 并不相同，所以这是「假象」而非全部
    混淆来源；它**不该被当成唯一的校正**，只是一个必须报告的量。
    """
    return math.log2(int(row["vocab_size"])) * density_gap(row, key)


def gap_variants(groups: dict, key: str) -> dict[str, dict[str, float]]:
    """同一组间差的三种口径。"""
    out: dict[str, dict[str, float]] = {"raw": {}, "floor": {}, "adjusted": {},
                                        "normalized": {}}
    for v, rs in groups.items():
        raw = statistics.fmean(float(r["probe_gaps"][key]) for r in rs)
        floor = statistics.fmean(floor_gap(r, key) for r in rs)
        bpb = statistics.fmean(float(r["val_bpb"]) for r in rs)
        out["raw"][v] = raw
        out["floor"][v] = floor
        out["adjusted"][v] = raw - floor
        out["normalized"][v] = raw / bpb if bpb else float("nan")
    return out


# ---------------------------------------------------------------------------
# 3b. 匹配整体 BPB 的比较 —— probe_curve 的唯一用途
# ---------------------------------------------------------------------------
# 上面三种口径都是在**事后修正**那个混淆。真正的解法是改变比较的对象：
# 现在只能拿整体 BPB 各不相同的模型互比组间差，而只要沿着轨迹走，
# 就能问出干净的问题 ——
#
#     「在**相同的语言建模质量**下，细粒度分词器的组合性劣势是否更小？」
#
# 前提是探针在每个评测点都测（`runner` 的 `probe_curve`）。旧数据没有轨迹，
# 本节会明确报「无法做」，而不是悄悄退化成一个错的数。
def probe_trajectory(row: dict) -> list[tuple[float, dict]]:
    """``[(val_bpb, gaps), ...]``，按 val_bpb 升序。

    以 **val_bpb 为横轴**而不是 step —— 要比较的是「同等质量下」，
    而不同分词器在同一 step 上的质量差得远（这正是混淆的来源）。
    """
    pts = [(float(b), dict(g)) for _, b, g in (row.get("probe_curve") or [])]
    return sorted(pts, key=lambda p: p[0])


def gap_at_bpb(row: dict, key: str, target: float) -> float:
    """在该 run 的轨迹上线性插值出 target BPB 处的组间差。超出范围返回 nan。"""
    pts = [(b, g[key]) for b, g in probe_trajectory(row) if key in g]
    if not pts:
        return float("nan")
    if target < pts[0][0] or target > pts[-1][0]:
        return float("nan")
    for (b0, v0), (b1, v1) in zip(pts, pts[1:]):
        if b0 <= target <= b1:
            return v0 if b1 == b0 else v0 + (target - b0) / (b1 - b0) * (v1 - v0)
    return pts[-1][1]


def common_bpb_range(groups: dict) -> tuple[float, float]:
    """所有变体都覆盖到的 BPB 区间。区间为空（或旧数据没有轨迹）时返回 nan。"""
    lo, hi = -math.inf, math.inf
    for rs in groups.values():
        for r in rs:
            pts = [b for b, _ in probe_trajectory(r)]
            if not pts:
                return float("nan"), float("nan")
            lo = max(lo, min(pts))
            hi = min(hi, max(pts))
    return lo, hi


def granularity(groups: dict) -> dict[str, float]:
    """分词器的粒度：探针文本上平均每个 token 覆盖多少字节（**与模型无关**）。"""
    out = {}
    for v, rs in groups.items():
        pb = rs[0].get("probe_bpb") or {}
        vals = [g["n_bytes"] / g["n_tokens"] for g in pb.values() if g.get("n_tokens")]
        out[v] = statistics.fmean(vals) if vals else float("nan")
    return out


def matched_bpb_table(groups: dict, target: float) -> dict:
    """在**同一个整体 BPB** 上比较各分词器的组间差。

    ρ 对的是**粒度**（bytes/token）而不是 BPB —— 因为 BPB 在这里被匹配掉了，
    没有变化可言；而主张本来就是关于「粒度」的。粒度是分词器的固有属性、
    与训练无关，所以这个相关不受「谁训练得更久」影响。

    同时给出原始匹配差与扣掉字节密度假象后的匹配差：两者差异就是
    「这个比较有多依赖那个度量假象」。
    """
    keys = available_gap_keys(groups)
    gran = granularity(groups)
    names = sorted(groups)
    out: dict = {"target": target, "granularity": gran, "probes": {}, "keys": keys}
    for key in keys:
        raw_m, adj_m = {}, {}
        for v in names:
            vals = [gap_at_bpb(r, key, target) for r in groups[v]]
            vals = [x for x in vals if x == x]
            floors = [floor_gap(r, key) for r in groups[v]]
            raw_m[v] = statistics.fmean(vals) if vals else float("nan")
            adj_m[v] = (statistics.fmean(vals) - statistics.fmean(floors)
                        if vals else float("nan"))
        keep = [v for v in names if raw_m[v] == raw_m[v] and gran[v] == gran[v]]
        out["probes"][key] = {
            "raw": raw_m,
            "adjusted": adj_m,
            "n_usable": len(keep),
            "rho_raw_vs_granularity": (
                spearman([gran[v] for v in keep], [raw_m[v] for v in keep])
                if len(keep) >= 3 else float("nan")),
            "rho_adjusted_vs_granularity": (
                spearman([gran[v] for v in keep], [adj_m[v] for v in keep])
                if len(keep) >= 3 else float("nan")),
        }
    return out


def _row_has_gap(row: dict, key: str) -> bool:
    """这条记录里有没有这个组间差键 —— ``probe_gaps`` 或 ``probe_curve`` 都算。

    两个来源对应两个不同的分析：
    - ``probe_gaps``（训练末尾一次）→ 第 3、4 节的事后修正；
    - ``probe_curve``（沿途每点）  → 第 5 节的匹配 BPB 比较。
    只认前者会让「有轨迹但末尾那次失败」的数据被误判为没有该键。
    """
    if key in (row.get("probe_gaps") or {}):
        return True
    return any(key in g for _, _, g in (row.get("probe_curve") or []))


def _variant_mean_gap(groups: dict, key: str) -> dict[str, float]:
    """每个变体在该组间差上的均值（只取 ``probe_gaps``，即训练末尾那一次）。"""
    out = {}
    for v, rs in groups.items():
        vals = [float(r["probe_gaps"][key]) for r in rs
                if key in (r.get("probe_gaps") or {})]
        if vals:
            out[v] = statistics.fmean(vals)
    return out


def _spread(d: dict[str, float]) -> float:
    """跨变体跨度 max−min。少于两个变体时无意义，返回 nan。"""
    return (max(d.values()) - min(d.values())) if len(d) >= 2 else float("nan")


def zero_point_verdict(cal: dict) -> dict:
    """零点偏置到底**破坏了什么** —— 这是第 6 节唯一该回答的问题。

    关键在于偏置是**跨变体的常数**，还是**随变体变**：

    ==================  ==========================================================
    偏置的结构           后果
    ==================  ==========================================================
    近似常数平移        所有组间差的**绝对值与符号**不可信（真效应可能整个被埋掉），
                        但跨变体的 **Spearman ρ 不受影响** —— ρ 只看秩序。
                        「谁更符合成分直觉」这个判决仍可用。
    随变体显著变化      连秩序一起破坏，ρ 也不可信，第 3、4 节作废。
    ==================  ==========================================================

    判据是 ``零点偏置的跨变体跨度 ÷ 组间差的跨变体跨度``。用比值而不是
    「偏置小于 0.05 就算没事」那种绝对阈值：**同一个 0.03 的偏置，在
    组间差跨度为 0.1 的语料上是灾难，在跨度为 2.0 的语料上无关紧要。**
    实测两端都有：wiki 的偏置是 −0.02~−0.05，md-mix 是 −0.17~−0.19 ——
    绝对阈值会把后者判死，而它其实同样近似常数。
    """
    out: dict = {"available": False}
    if not cal.get("available"):
        return out
    measured = cal["measured"]
    off_spread = _spread(measured)
    axes = {}
    for k in CROSSED_GAP_KEYS:
        g = _variant_mean_gap(cal["_groups"], k) if "_groups" in cal else {}
        if len(g) < 2:
            continue
        gs = _spread(g)
        axes[k] = {
            "label": GAP_LABELS.get(k, k),
            "gap": g,
            "gap_spread": gs,
            # 组间差跨度为 0 时比值无定义（不是无穷大）—— 那说明该探针在
            # 所有变体上给出同一个数，本身就该单独报出来。
            "shift_ratio": (off_spread / gs) if gs else float("nan"),
        }
    ratios = [a["shift_ratio"] for a in axes.values()
              if not math.isnan(a["shift_ratio"])]
    worst = max(ratios) if ratios else float("nan")
    # 0.25 是**约定**，不是自然常数：偏置的跨变体起伏小于信号起伏的四分之一时，
    # 它至多在近似并列的变体之间翻转名次，不会整体改写排序。
    if math.isnan(worst):
        kind, note = "unknown", "算不出比值（缺组间差或变体不足）"
    elif worst < 0.25:
        kind = "constant"
        note = ("零点偏置跨变体起伏极小 → **近似常数平移**：绝对差值与符号不可信，"
                "跨变体 ρ 基本不受影响")
    else:
        kind = "variant-dependent"
        note = ("零点偏置**随变体显著变化** → 连排序一起破坏，第 3、4 节作废")
    return {
        "available": True,
        "offset": measured,
        "offset_spread": off_spread,
        "offset_mean": statistics.fmean(measured.values()) if measured else float("nan"),
        "axes": axes,
        "worst_ratio": worst,
        "kind": kind,
        "note": note,
    }


_NULL_REP_KEY_RE = re.compile(r"^null_a(?:_(\d+))?_minus_null_b(?:_(\d+))?$")


def _null_keys_by_rep(row: dict) -> dict[int, str]:
    """该行里出现过的零假设键 → ``{重复序号: 键名}``（第 0 组无后缀）。"""
    out: dict[int, str] = {}
    for k in (row.get("probe_gaps") or {}):
        m = _NULL_REP_KEY_RE.match(k)
        if m:
            out[int(m.group(1)) if m.group(1) else 0] = k
    return out


def null_replicate_report(groups: dict) -> dict:
    """零假设的**重复配对**：把「配对实现的方差」从「系统偏置」里分出来。

    第 0 组（``null_a`` / ``null_b``）与第 r 组（``null_a_r`` / ``null_b_r``）
    的**配对完全相同**，只有掷硬币的序列不同（见 ``compositional.null_reps``）。
    于是 r 之间的差异就只含「这一次掷硬币落在哪」的方差 —— 这正是单次测量
    分不开的那一部分。

    ⚠️ **两个问题不同，别混为一谈：**

    ====================  ==================================================
    量的东西               回答的问题
    ====================  ==================================================
    同一实现内、跨分词器   这个偏置**会不会扭曲 ρ**？（是常数平移就无害）
    同一分词器、跨实现     这个偏置**这个数值本身准不准**？
    ====================  ==================================================

    第一问由 :func:`zero_point_verdict` 回答（实测 md-mix 的跨变体跨度只有
    0.0215，确实近似常数平移）。第二问只有本函数能回答 —— 而且它可能给出
    完全不同的图景：**所有分词器共用同一次掷硬币**，所以那个「常数」的
    数值可以整体漂移。若跨实现的标准差与偏置本身同量级，那么
    「偏置是 −0.18」这句话就不能当作一个已知的修正量来用。

    没有重复组时返回 ``{"available": False}`` —— 由调用方明确报「没做重复」，
    而不是把单次实现值当成期望值。
    """
    per_variant: dict[str, dict[int, float]] = {}
    for v, rs in groups.items():
        got: dict[int, list[float]] = {}
        for r in rs:
            for rep, k in _null_keys_by_rep(r).items():
                val = (r.get("probe_gaps") or {}).get(k)
                if isinstance(val, (int, float)) and val == val:
                    got.setdefault(rep, []).append(float(val))
        if got:
            per_variant[v] = {rep: statistics.fmean(vals)
                              for rep, vals in got.items()}

    reps = sorted({rep for d in per_variant.values() for rep in d})
    if len(reps) < 2:
        return {"available": False, "reps": reps}

    # 每个重复号上一个「全体分词器共用的实现值」= 跨变体均值
    rep_mean = {r: statistics.fmean(d[r] for d in per_variant.values() if r in d)
                for r in reps}
    rep_values = [rep_mean[r] for r in sorted(rep_mean)]
    across_rep_std = (statistics.stdev(rep_values)
                      if len(rep_values) > 1 else float("nan"))

    # 每个重复号内部，偏置跨分词器的起伏（这才是会扭曲 ρ 的那一项）
    within = [max(d[r] for d in per_variant.values() if r in d)
              - min(d[r] for d in per_variant.values() if r in d)
              for r in sorted(rep_mean)]
    within_rep_spread = statistics.fmean(within) if within else float("nan")

    ratio = (across_rep_std / within_rep_spread
             if within_rep_spread and not math.isnan(across_rep_std) else float("nan"))
    #
    # ⚠️ 方向别搞反：跨实现起伏**大**是坏消息，不是好消息。
    #    - 跨实现起伏小 → 不管硬币怎么掷，偏置都差不多 → 它是个**可估计的真实偏置**，
    #      可以写进论文并给出误差；
    #    - 跨实现起伏大 → 那个数主要由「这一次共用抽样落在哪」决定 → 它是个
    #      **估不准的随机量**，只能说「区间是这么大」，不能说「修正是 X」。
    #    第一版我把这两个分支写反了（大起伏判成「真实偏置」），
    #    字面上读起来还挺顺 —— 所以这里留一条注释和一条测试把它钉死。
    if math.isnan(ratio):
        kind, note = "unknown", "算不出比值"
    elif ratio <= 1.0:
        kind = "stable"
        note = ("跨实现起伏不超过实现内起伏 → 偏置在重复之间**稳定**，"
                "是一个可估计的真实偏置，可以给出数值与误差")
    else:
        kind = "draw-dominated"
        note = ("跨实现起伏远大于实现内起伏 → 偏置的数值由**那一次共用抽样**主导，"
                "不可当作已知修正量引用（只能报区间，不能报一个数）")

    # ---- 最要紧的那一问：到底有没有**系统性**零点偏置？----
    # 单次测量回答不了（它只是一次实现值）。有重复之后可以：把 R 个实现的
    # 均值与它的标准误比一下。若与 0 分不开，那么之前那个"偏置"根本不存在，
    # 只是一次 1σ 抽样 —— 而这一点会直接推翻基于单次测量下的任何结论。
    n_rep = len(rep_values)
    pooled_mean = statistics.fmean(rep_values)
    sem = across_rep_std / math.sqrt(n_rep) if n_rep > 1 else float("nan")
    t_zero = (abs(pooled_mean) / sem
              if sem and not math.isnan(sem) and sem > 0 else float("nan"))
    systematic = None if math.isnan(t_zero) else bool(t_zero >= 3.0)

    return {
        "available": True,
        "reps": reps,
        "per_variant": per_variant,
        "rep_mean": rep_mean,
        "across_rep_std": across_rep_std,
        "within_rep_spread": within_rep_spread,
        "ratio": ratio,
        "kind": kind,
        "note": note,
        "pooled_mean": pooled_mean,
        "sem": sem,
        "t_vs_zero": t_zero,
        "systematic": systematic,
    }


_REP_KEY_RE = re.compile(
    r"^(?P<a>.+?)_(?P<ra>\d+)_minus_(?P<b>.+?)_(?P<rb>\d+)$")


def crossed_replicate_report(groups: dict) -> dict:
    """**交叉组的窗口抽样方差**：换一批窗口，判决依据会动多少。

    ⚠️ 与 :func:`null_replicate_report` 量的**不是同一个方差**，别混：

    ==================  ==============  ============  ==========================
    机制                固定什么        换什么        量到的方差
    ==================  ==============  ============  ==========================
    ``null_reps``       窗口、配对      掷硬币        配对实现的方差（零假设组）
    ``window_reps``     规则、配对方式  窗口          窗口抽样的方差（交叉组）
    ==================  ==============  ============  ==========================

    为什么必须有第二个：**全项目的判决压在交叉组的组间差上，而它此前只有
    单次估计**。零假设那一侧的方差再清楚，也说明不了交叉组这一侧有多稳 ——
    它们连抽样机制都不同（交叉组是确定性极值挑选，没有掷硬币）。

    数据里没有带重复后缀的交叉键时返回 ``{"available": False}``。
    """
    per_key: dict[str, dict[str, dict[int, float]]] = {}
    for v, rs in groups.items():
        for row in rs:
            for k, val in (row.get("probe_gaps") or {}).items():
                m = _REP_KEY_RE.match(k)
                if not m or m.group("a").startswith("null"):
                    continue        # 零假设走另一个函数
                if not isinstance(val, (int, float)) or val != val:
                    continue
                base = f"{m.group('a')}_minus_{m.group('b')}"
                per_key.setdefault(base, {}).setdefault(v, {})[int(m.group("ra"))] = float(val)
    if not per_key:
        return {"available": False}

    out: dict[str, dict] = {}
    for base, by_var in per_key.items():
        reps = sorted({r for d in by_var.values() for r in d})
        if len(reps) < 2:
            continue
        # 每个重复号上，各变体的均值（该实现的"全体"）
        rep_mean = {r: statistics.fmean(d[r] for d in by_var.values() if r in d)
                    for r in reps}
        vals = [rep_mean[r] for r in sorted(rep_mean)]
        # 每个变体跨重复的标准差 —— 这才是"换一批窗口，这个变体的组间差动多少"
        per_var = {}
        for v, d in by_var.items():
            xs = [d[r] for r in sorted(d)]
            if len(xs) >= 2:
                per_var[v] = {"values": xs, "mean": statistics.fmean(xs),
                              "std": statistics.stdev(xs)}
        stds = [p["std"] for p in per_var.values()]
        # ---- 名次稳定性：这才是判决真正需要的东西 ----
        # 各变体是**一起动**的（换一批窗口，所有变体的组间差同时上浮或下沉），
        # 所以「跨重复标准差」看起来吓人，却未必动名次 —— 共享平移在排序里抵消。
        # 判决用的正是名次，所以必须单独算它的稳定性。
        mean_order = sorted(per_var, key=lambda v: per_var[v]["mean"])
        pos_mean = {v: i for i, v in enumerate(mean_order)}

        def _rank_map(order: list[str]) -> dict[str, int]:
            return {v: i for i, v in enumerate(order)}

        rank_orders: dict[int, list[str]] = {}
        for r in reps:
            # ⚠️ 不要叫 vals：外层已经有一个 vals（跨重复均值列表），
            #    重名会让下面 statistics.stdev(vals) 拿到这个字典。
            rep_vals = {v: dd[r] for v, dd in by_var.items() if r in dd}
            if len(rep_vals) >= 3:
                rank_orders[r] = sorted(rep_vals, key=lambda v: rep_vals[v])
        rank_rhos: dict[int, float] = {}
        for r, order in rank_orders.items():
            rk = _rank_map(order)
            common = [v for v in mean_order if v in rk]
            if len(common) >= 3:
                rank_rhos[r] = spearman([float(pos_mean[v]) for v in common],
                                        [float(rk[v]) for v in common])
        out[base] = {
            "label": GAP_LABELS.get(base, base),
            "reps": reps,
            "rep_mean": rep_mean,
            "across_rep_std": statistics.stdev(vals) if len(vals) > 1 else float("nan"),
            "per_variant": per_var,
            # 典型量级：各变体跨重复标准差的均值。判决要跨变体比排序，
            # 所以这个数就是「排序的分辨率」的直接对手。
            "mean_variant_std": statistics.fmean(stds) if stds else float("nan"),
            "max_variant_std": max(stds) if stds else float("nan"),
            "mean_order": mean_order,
            "rank_orders": rank_orders,
            "rank_rhos": rank_rhos,
            "worst_rank_rho": min(rank_rhos.values()) if rank_rhos else float("nan"),
            # 相邻名次的最小间隔 —— 与跨重复标准差对比才有意义
            "min_adjacent_gap": min(
                per_var[mean_order[i + 1]]["mean"] - per_var[mean_order[i]]["mean"]
                for i in range(len(mean_order) - 1)
            ) if len(mean_order) >= 2 else float("nan"),
        }
    if not out:
        return {"available": False}
    return {"available": True, "keys": out}


def _key_group_names(key: str) -> tuple[str, str]:
    """从组间差键名反解出两个组名，**支持重复后缀**。

    ``GAP_PAIRS[key]`` 只对主键有效。重复键（``rare_free_1_minus_common_free_1``）
    不在表里 —— 而跨窗口稳定性分析恰恰必须用到它们，因为要按重复号复算 ρ。
    """
    a, _, b = key.partition("_minus_")
    return a, b


def _floor_gap_any(row: dict, key: str) -> float:
    """:func:`floor_gap` 的通用版：接受带重复后缀的键名。"""
    a, b = _key_group_names(key)
    pb = row["probe_bpb"]
    dens = (pb[a]["n_tokens"] / pb[a]["n_bytes"]
            - pb[b]["n_tokens"] / pb[b]["n_bytes"])
    return math.log2(int(row["vocab_size"])) * dens


def _granularity_any(row: dict, key: str) -> float:
    """该键对应的两组的平均粒度（bytes/token），与模型无关。"""
    a, b = _key_group_names(key)
    pb = row["probe_bpb"]
    vals = [pb[g]["n_bytes"] / pb[g]["n_tokens"] for g in (a, b)
            if (pb.get(g) or {}).get("n_tokens")]
    return statistics.fmean(vals) if vals else float("nan")


def _rep_key(base: str, r: int) -> str:
    """``rare_free_minus_common_free`` + 2 → ``rare_free_2_minus_common_free_2``。

    ⚠️ 不是 ``<主键>_<r>``。两种写法都说得通，但入库数据用前者。
    """
    if r == 0:
        return base
    a, b = _key_group_names(base)
    return f"{a}_{r}_minus_{b}_{r}"


def matched_bpb_rho_by_replicate(groups: dict, n_reps: int = 4) -> dict:
    """§5 的 ρ，在**跨窗口重复**上复算 R 遍 —— 它是稳的还是某次抽样的产物？

    为什么必须有这一节：§7 证明**原始差口径**的中段名次换一批窗口就塌
    （σ 是相邻名次间隔的 9.3~15.3 倍）。而 H2 的证据此前主要靠中段 ——
    把排序摆出来看，`byte` 在两个口径下都是末位，**差异全在最不稳的中段**。

    §5 是另一套口径（插值到同一整体 BPB，再对粒度求相关），
    所以问题变成：**那个 ρ 是稳的，还是同样脆？**

    ⚠️ 这一节与 §7 的分工：§7 判「绝对值能不能引用」，本节判
    「**匹配 BPB 口径下的结论**能不能经得起重抽样」。两者都不合格的口径
    就不该写进论文。
    """
    lo, hi = common_bpb_range(groups)
    if not (lo == lo and hi == hi):
        return {"available": False, "reason": "没有可用的 probe_curve 轨迹"}
    target = (lo + hi) / 2
    out: dict = {"available": True, "target": target, "lo": lo, "hi": hi, "probes": {}}
    for base in CROSSED_GAP_KEYS:
        rows = []
        for r in range(n_reps):
            key = _rep_key(base, r)
            xs, raw, adj = [], [], []
            for v in sorted(groups):
                rs = groups[v]
                if not rs:
                    continue
                g = gap_at_bpb(rs[0], key, target)
                if g != g:
                    continue
                xs.append(_granularity_any(rs[0], key))
                raw.append(g)
                adj.append(g - _floor_gap_any(rs[0], key))
            if len(xs) < 3:
                continue
            rows.append({"rep": r, "rho_raw": spearman(xs, raw),
                         "rho_adj": spearman(xs, adj), "n": len(xs)})
        if not rows:
            continue
        raw_v = [x["rho_raw"] for x in rows]
        adj_v = [x["rho_adj"] for x in rows]
        out["probes"][base] = {
            "label": GAP_LABELS.get(base, base),
            "rows": rows,
            "raw": raw_v,
            "adj": adj_v,
            "raw_span": max(raw_v) - min(raw_v),
            "adj_span": max(adj_v) - min(adj_v),
            # 同号 = 这个口径的**方向**不是抽样偶然
            "raw_same_sign": all(v > 0 for v in raw_v) or all(v < 0 for v in raw_v),
            "adj_same_sign": all(v > 0 for v in adj_v) or all(v < 0 for v in adj_v),
        }
    return out


# 小样本 t 的临界值（双侧 p=0.05）。df≥6 之后取 3.0 与项目其它地方的约定一致。
_T_CRIT = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def _t_crit(df: int) -> float:
    return _T_CRIT.get(df, 3.0)


def window_paired_test(groups: dict) -> dict:
    """**同一个窗口网格内**的配对比较 —— 把共享平移消掉。

    为什么 Welch t 不够，而且不只是「漏了一项」
    -------------------------------------------------
    换一批窗口时，**所有变体的组间差同时上浮或下沉**（共享平移，§7 实测：
    r=1 全员偏低、r=3 全员偏高）。那是一个**系统性位移**。

    于是 §2 的 t 有两处错：

    1. 它把窗口抽样固定住，所以那一项方差**根本没进误差棒**；
    2. 更要命的是**误差模型不对** —— 共享位移在「同一网格内比较两个变体」时
       **自动抵消**，在「把各变体当独立样本比」时不会。后者会把一个共享位移
       误算成两个变体之间的真实差异。

    正确做法：对每个窗口重复 r，在**同一网格内**算 ``gap(v1) − gap(v2)``，
    位移消掉，剩下的残差才是这个差异的真实不确定度。

    ⚠️ 这一节量的是**窗口抽样**那一项。训练种子那一项由 §2 的 Welch t 量。
    两者独立，合成时要**平方相加**（见报告 §8 的说明），不能只报其中一个。
    """
    probes = {}
    for base in CROSSED_GAP_KEYS:
        # ⚠️ 直接按名字探测重复号，不要用正则去猜格式：键名是
        #    ``rare_free_1_minus_common_free_1``（后缀在**每个组名**上），
        #    不是 ``<主键>_1``。用错格式会静默地一个重复都找不到，
        #    然后这一节永远报「不可用」—— 而且看起来像「数据里没有重复」。
        sample = next((r.get("probe_gaps") or {} for rs in groups.values()
                       for r in rs if r.get("probe_gaps")), {})
        keys = [_rep_key(base, 0)]
        r = 1
        while _rep_key(base, r) in sample:
            keys.append(_rep_key(base, r))
            r += 1
        names = sorted(groups)
        per_pair = {}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                deltas = []
                for k in keys:
                    va = _variant_gap(groups, a, k)
                    vb = _variant_gap(groups, b, k)
                    if va is not None and vb is not None:
                        deltas.append(va - vb)
                if len(deltas) < 2:
                    continue
                m = statistics.fmean(deltas)
                sd = statistics.stdev(deltas)
                sem = sd / math.sqrt(len(deltas))
                t = abs(m) / sem if sem > 0 else float("inf")
                crit = _t_crit(len(deltas) - 1)
                per_pair[(a, b)] = {
                    "a": a, "b": b, "deltas": deltas, "n": len(deltas),
                    "mean": m, "std": sd, "sem": sem, "t": t, "t_crit": crit,
                    "separated": t >= crit,
                }
        if per_pair:
            probes[base] = {
                "label": GAP_LABELS.get(base, base),
                "pairs": per_pair,
                "n_grids": max(p["n"] for p in per_pair.values()),
            }
    return {"available": bool(probes), "probes": probes}


def _variant_gap(groups: dict, variant: str, key: str) -> float | None:
    """该变体在该键上的均值（``probe_gaps``）。缺键或全 nan 时返回 None。"""
    vals = [float(r["probe_gaps"][key]) for r in groups.get(variant, [])
            if key in (r.get("probe_gaps") or {})]
    vals = [v for v in vals if v == v]
    return statistics.fmean(vals) if vals else None


def combined_pairwise_test(main: dict, winrep: dict) -> dict:
    """把**两个独立的方差来源**合到一起：训练种子 + 窗口抽样。

    ⚠️ 为什么必须合，以及为什么**配对检验单独用会骗人**
    ----------------------------------------------------
    winrep 臂的构造是「**1 个 seed × R 个窗口网格**」。在同一个网格内比较
    两个变体，网格位移确实消掉了 —— 但**两个变体的种子差异消不掉**：
    它在那里是一个**常数**，于是被算进均值，而**完全不进跨网格方差**。

    后果是配对检验对几乎每一对都报「显著」，哪怕差异全部来自那一次种子的
    运气。实测 md-mix rare_free 上的 `bpe-16000 vs bpe-8000`：

        配对网格 SEM = 0.0017  → t = 5.61   「显著」
        主臂 6 个种子的 SEM = 0.0317（大 19 倍）→ 合并后 t = 0.31

    两个来源都真、且独立，所以 **SE_total = √(SE_seed² + SE_grid²)**。
    只报其中一个必然给出过窄的误差棒 —— 而这一节存在的理由就是别再犯那个错。

    Args:
        main: 多 seed、单网格的主臂（种子方差来源）。
        winrep: 单 seed、多网格的窗口重复臂（窗口方差来源）。
    """
    out: dict = {"available": True, "probes": {}}
    pt = window_paired_test(winrep)
    if not pt["available"]:
        return {"available": False, "reason": "winrep 臂没有窗口重复键"}

    for base, d in pt["probes"].items():
        rows = []
        for (a, b), p in d["pairs"].items():
            sa = _variant_seed_sem(main, a, base)
            sb = _variant_seed_sem(main, b, base)
            if sa is None or sb is None:
                continue
            se_seed = math.sqrt(sa ** 2 + sb ** 2)
            se_grid = p["sem"]
            se_tot = math.sqrt(se_seed ** 2 + se_grid ** 2)
            t = abs(p["mean"]) / se_tot if se_tot > 0 else float("inf")
            rows.append({
                "a": a, "b": b, "delta": p["mean"],
                "se_seed": se_seed, "se_grid": se_grid, "se_total": se_tot,
                "t": t, "separated": t >= 3.0,
                # 谁在主导误差棒 —— 这一列是这一节的重点
                "grid_share": (se_grid ** 2) / (se_tot ** 2) if se_tot else float("nan"),
                "t_if_only_grid": p["t"],
            })
        if rows:
            # 按 |Δ| 升序：最难分开的排前面（中段就在那里）
            rows.sort(key=lambda r: abs(r["delta"]))
            out["probes"][base] = {
                "label": d["label"], "rows": rows,
                "n_sep": sum(1 for r in rows if r["separated"]),
                "n": len(rows),
            }
    return out


def _variant_seed_sem(groups: dict, variant: str, key: str) -> float | None:
    """主臂上该变体在该组间差上的**种子间**标准误。样本 <2 时返回 None。"""
    vals = [float(r["probe_gaps"][key]) for r in groups.get(variant, [])
            if key in (r.get("probe_gaps") or {})]
    vals = [v for v in vals if v == v]
    if len(vals) < 2:
        return None
    return statistics.stdev(vals) / math.sqrt(len(vals))


def effective_sample_gain(se_small: float, se_large: float,
                          budget_ratio: float) -> dict:
    """探针预算翻 ``budget_ratio`` 倍，**等效**于多少倍独立样本？

    ⚠️ 这一问是「探针预算」那一臂存在的全部理由。

    若组内的窗口彼此独立，标准误应按 ``1/√k`` 下降：预算 ×4 → SE ×0.50。
    实测（2026-10-02，两语料 × 两探针，各 6 run × 4 窗口网格）：

    ==========  ========  ========  ========  ==================
    语料         预算比     SE 比值   期望      等效独立样本倍率
    ==========  ========  ========  ========  ==================
    wiki        ×4        0.75      0.50      **1.7**
    md-mix      ×4        0.65      0.50      2.3
    ==========  ========  ========  ========  ==================

    （表里是**均值之比**。若改成**逐对比值的均值**，wiki 是 0.88、
    md-mix 是 0.66 —— 两个聚合都是真的，含义不同：前者是「整体精度提升多少」，
    后者是「典型一对提升多少」。此处用前者，因为它就是本函数的输入形态。）

    **wiki 上预算翻四倍，等效独立样本只涨约 1.7 倍（逐对比值口径下 1.3 倍）。**
    原因是极端窗口组内部的窗口**高度相关** —— 它们是「最稀有的 n 个窗口」，
    几乎必然挤在同一片稀有字区域里，多取窗口只是把同一批文本结构多平均几遍。

    于是「你的探针功效不够」这个反对**不成立**：分辨率上限由**语料的稀有
    文本结构**决定，不由探针预算决定。报告 §8 里那些分不开的中段对比，
    加预算也分不开（wiki 实测：n=32 时 10/15，n=128 时 10/15，
    `rare_bound` 甚至降到 9/15）。

    Args:
        se_small: 小预算下的标准误。
        se_large: 大预算下的标准误。
        budget_ratio: 大/小（窗口数之比），如 128/32 = 4。
    """
    if not (se_small > 0 and se_large > 0) or budget_ratio <= 0:
        return {"available": False}
    observed = se_large / se_small
    expected = 1.0 / math.sqrt(budget_ratio)
    n_eff_gain = (se_small / se_large) ** 2
    return {
        "available": True,
        "budget_ratio": budget_ratio,
        "observed_ratio": observed,
        "expected_ratio": expected,
        # ⚠️ 定义成「等效样本倍率 ÷ 名义预算倍率」而不是「观测/期望」：
        #    后者在独立样本下是 1.0，相关窗口下**大于** 1 —— 字面上
        #    「efficiency > 1」读起来像好事，实际是坏消息。方向反过一次。
        #    现在：独立样本 = 1.0；相关窗口 < 1，含义是「花了这么多只买到这么多」。
        "efficiency": n_eff_gain / budget_ratio if budget_ratio else float("nan"),
        "n_eff_gain": n_eff_gain,
    }


def control_calibration(groups: dict) -> dict:
    """零假设对照的标定：**两组文本匹配时，量到的差偏离 0 多少**。

    零假设组（``null_a`` / ``null_b``）在**构造上**真实差异为 0（配对保证了
    两组在稀有度与 PMI 上都匹配），所以模型量到的那个差就是
    **度量零点偏置 + 噪声**。

    ⚠️ **它不能裁判「该不该扣字节密度假象」** —— 这一点必须说清，
    否则会从一个 0 得出一个它支撑不了的结论：

    - 配对同时让两组的 token 密度也匹配了（Δ(tokens/byte) ≈ 0），
      因此这里预测的假象**本来就是 0**，实测 0 与预测 0 的一致说明不了取舍；
    - 「扣掉 log2(V)·Δ密度」是个**建模选择**，不是能用对照测出来的事实。
      密度项本来就是 BPB 定义的一部分；扣它等于把问题从「端到端压缩」
      改成「每 token 难度」。两者都对，但回答的问题不同。

    它真正排除的是一整类可能的错误：**配对/抽样过程本身引入的偏置**。
    偏置一旦非零，它就污染所有真实组的差值 —— 但**污染的方式取决于它的结构**：
    近似常数平移只毁绝对值，随变体变则连排序一起毁。这一点由
    :func:`zero_point_verdict` 量化，不要在这里下结论。

    没有零假设键时返回 ``{"available": False}``，由调用方明确报「无法标定」，
    而不是悄悄跳过。
    """
    key = CONTROL_GAP_KEYS[0]
    # ⚠️ 不能用 available_gap_keys()：它只筛**主轴**键（那是判决用的），
    # 拿它查零假设键永远查不到，于是这一节会永远报「无法标定」。
    rows = [r for rs in groups.values() for r in rs]
    if not rows or not all(_row_has_gap(r, key) for r in rows):
        return {"available": False, "probe": key}
    measured, predicted = {}, {}
    for v, rs in groups.items():
        vals = [float(r["probe_gaps"][key]) for r in rs
                if key in (r.get("probe_gaps") or {})]
        if not vals:
            continue
        measured[v] = statistics.fmean(vals)
        predicted[v] = statistics.fmean(floor_gap(r, key) for r in rs)
    return {
        "available": True,
        "probe": key,
        "label": GAP_LABELS.get(key, key),
        "measured": measured,
        "predicted": predicted,
        # zero_point_verdict 要用它算组间差跨度；不放进 __repr__ 之类的路径。
        "_groups": groups,
    }


def available_gap_keys(groups: dict) -> list[str]:
    """所有变体**都**报了的组间差键。

    交叉对在候选窗口不足时只是不出现（``runner.probe_gaps`` 的设计），
    所以分析必须容忍缺失，而不是 KeyError —— 缺哪个键本身就是一条信息。
    """
    rows = [r for rs in groups.values() for r in rs]
    return [k for k in CROSSED_GAP_KEYS
            if all(_row_has_gap(r, k) for r in rows)]


def rho_table(groups: dict, dkey: str = "val_bpb") -> list[dict]:
    """每个主轴探针的 ρ，× 三种口径 × 逐点剔除。

    这一张表就是本模块存在的理由：四个数四个结论，所以**不许只报一个**。

    数据里缺某个主轴探针时跳过它（并在报告里说明），不抛异常。
    """
    bpbs = variant_mean(groups, dkey)
    names = sorted(groups)
    out = []
    for key in CROSSED_GAP_KEYS:
        if key not in available_gap_keys(groups):
            out.append({"probe": key, "label": GAP_LABELS.get(key, key),
                        "modes": {}, "floor_share": {},
                        "missing": True})
            continue
        gv = gap_variants(groups, key)
        row: dict = {"probe": key, "label": GAP_LABELS.get(key, key), "modes": {}}
        for mode in ("raw", "adjusted", "normalized"):
            series = gv[mode]
            entry = {"all": spearman([bpbs[v] for v in names],
                                     [series[v] for v in names])}
            for drop in names:
                keep = [v for v in names if v != drop]
                if len(keep) >= 3:
                    entry[f"drop:{drop}"] = spearman(
                        [bpbs[v] for v in keep], [series[v] for v in keep])
            row["modes"][mode] = entry
        row["floor_share"] = {
            v: (abs(gv["floor"][v]) / abs(gv["raw"][v]) if gv["raw"][v] else 0.0)
            for v in names
        }
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def _verdict(rho: float) -> str:
    if rho != rho:
        return "无法计算"
    if rho >= 0.7:
        return "一致（不支持核心主张）"
    if rho <= 0.3:
        return "不一致（支持核心主张）"
    return "中间地带"


def format_report(groups: dict, dkey: str = "val_bpb",
                  main_groups: dict | None = None) -> str:
    o: list[str] = []
    a = o.append
    n_runs = sum(len(v) for v in groups.values())
    a("=" * 92)
    a(f"pilot 判决审视 —— {len(groups)} 个变体 / {n_runs} 个 run")
    a("=" * 92)

    a("\n## 1. 收敛诊断（LR 归一化）\n")
    a("朴素判据（末端降幅 ÷ 全程均降）测的是 LR 调度，不是收敛 —— 两者若结论不同，以归一化者为准。\n")
    a(f"{'变体':<14}{'首值':>9}{'末值':>9}{'朴素比值':>11}{'归一化比值':>13}  判定")
    for r in convergence_report(groups):
        a(f"{r['variant']:<14}{r['start']:>9.4f}{r['end']:>9.4f}"
          f"{r['naive_ratio']:>11.2f}{r['norm_ratio']:>13.2f}  "
          + ("仍在学习（欠训练）" if not r["converged"] else "接近收敛"))

    n_runs = max((len(v) for v in groups.values()), default=0)
    a(f"\n## 2. 显著性（Welch t，每组 {n_runs} 个 run）\n")
    if n_runs < 2:
        a("⚠️ **每组只有 1 个 run，Welch t 根本算不出来。** 下表一律标「无法判定」——")
        a("   它**不等于**「差异在噪声内」。单 seed 只能看差值本身，谈不了噪声。\n")
    a(f"{'对比':<30}{'Δ':>10}{'合并SEM':>10}{'t':>8}  判定")
    for p in pairwise_significance(groups, dkey):
        if p["decidable"]:
            sestr, tstr = f"{p['se']:>10.4f}", f"{p['t']:>8.2f}"
            judge = "显著" if p["significant"] else "**噪声内**"
        else:
            sestr, tstr = f"{'—':>10}", f"{'—':>8}"
            judge = f"**无法判定**（n={p['n_a']}/{p['n_b']}，算不出 t）"
        a(f"{p['a']+' vs '+p['b']:<30}{p['delta']:>+10.4f}{sestr}{tstr}  {judge}")

    a("\n## 3. 字节密度混淆\n")
    a("Δ(tokens/byte) 与它的假象幅度 —— **只由分词器决定，不需要训练**。\n")
    bpbs = variant_mean(groups, dkey)
    names = sorted(groups)
    # 用 join 拼整行后一次 append：a = o.append 不接受 end= 关键字。
    a(f"{'变体':<14}{'val_bpb':>10}" + "".join(
        f"{'Δ密度(' + k[:18] + ')':>30}" for k in CROSSED_GAP_KEYS
    ))
    for v in names:
        a(f"{v:<14}{bpbs[v]:>10.4f}" + "".join(
            f"{density_gap(groups[v][0], k):>+30.5f}" for k in CROSSED_GAP_KEYS
        ))
    a("\n各组间差里，假象占真实差的比例：")
    for row in rho_table(groups, dkey):
        if row.get("missing"):
            a(f"  {row['probe']} —— **数据里没有这个键**，跳过（检查探针是否真的跑出来了）")
            continue
        a(f"  {row['probe']}")
        for v in names:
            a(f"      {v:<14} {row['floor_share'][v]*100:>7.1f}%")

    a("\n## 4. ρ：三种口径 × 逐点剔除\n")
    a("**不许只报一个数。** 四种处理给出四个结论时，说明这个判决承载不了任何主张。\n")
    for row in rho_table(groups, dkey):
        if row.get("missing"):
            a(f"### {row['probe']}（{row['label']}）")
            a("  **数据里没有这个键** —— 无法评估。先确认探针真的跑出来了。\n")
            continue
        a(f"### {row['probe']}（{row['label']}）")
        for mode, label in (("raw", "原始差"), ("adjusted", "扣掉字节假象"),
                            ("normalized", "除以整体 BPB")):
            entry = row["modes"][mode]
            a(f"  {label:<14} ρ(全部) = {entry['all']:+.3f}  {_verdict(entry['all'])}")
            drops = {k.split(":", 1)[1]: val for k, val in entry.items()
                     if k.startswith("drop:")}
            if drops:
                spread = max(drops.values()) - min(drops.values())
                a(f"                逐点剔除范围 [{min(drops.values()):+.3f}, "
                  f"{max(drops.values()):+.3f}]（跨度 {spread:.3f}）")
                worst = max(drops.items(), key=lambda kv: abs(kv[1] - entry["all"]))
                a(f"                最敏感：去掉 {worst[0]} → {worst[1]:+.3f}")
        a("")

    # ---- 5. 匹配整体 BPB ----
    a("\n## 5. 匹配整体 BPB 的比较（probe_curve 的用途）\n")
    lo, hi = common_bpb_range(groups)
    if lo != lo or hi <= lo:
        a("**无法做**：数据里没有 `probe_curve`（或轨迹区间不重叠）。")
        a("这一节要求探针在**每个评测点**都测过 —— 见 `runner.run_one` 里的 `probe_curve`。")
        a("旧数据（只有末尾一次探针评测）无法回答这个问题，只能靠上面第 3、4 节的事后修正。\n")
    else:
        a(f"所有变体共同覆盖的 BPB 区间：**[{lo:.4f}, {hi:.4f}]**")
        a("在这一区间内，各分词器的**语言建模质量相同**，于是组间差可以干净地比较。\n")
        gran = granularity(groups)
        a("粒度（探针文本上平均字节/token，**与训练无关**）：")
        a("  " + "   ".join(f"{v}={gran[v]:.2f}" for v in sorted(gran)))
        a("")
        a("ρ 对的是**粒度**而不是 BPB —— BPB 在这里被匹配掉了，没有变化可言；")
        a("而主张本来就是关于粒度的。粒度是分词器的固有属性，不受「谁训练得更久」影响。\n")
        targets = [lo + (hi - lo) * f for f in (0.25, 0.5, 0.75)]
        for key in available_gap_keys(groups):
            a(f"### {key}（{GAP_LABELS.get(key, key)}）")
            a(f"  {'目标BPB':>9}{'ρ(原始差,粒度)':>18}{'ρ(扣假象,粒度)':>18}  可用变体")
            for t in targets:
                tb = matched_bpb_table(groups, t)
                pr = tb["probes"][key]
                a(f"  {t:>9.4f}{pr['rho_raw_vs_granularity']:>+18.3f}"
                  f"{pr['rho_adjusted_vs_granularity']:>+18.3f}  {pr['n_usable']}")
            # 细表只打一个中点，避免报告过长
            mid = matched_bpb_table(groups, targets[1])["probes"][key]
            a(f"  （中点 {targets[1]:.4f} 上的实际值）")
            for v in sorted(groups):
                a(f"      {v:<14} 原始 {mid['raw'][v]:+.4f}   "
                  f"扣假象 {mid['adjusted'][v]:+.4f}")
            a("")
        a("⚠️ 能匹配的区间是**训练早中期**（各变体 BPB 轨迹的交集）。")
        a("   它比「训练结束时」更能说明机制，但离收敛更远 —— 两条都要写进 limitation。")
        a("")

    # ---- 5.1 匹配 BPB 口径的 ρ 在跨窗口重复上稳不稳 ----
    mr = matched_bpb_rho_by_replicate(groups)
    if mr["available"] and mr["probes"]:
        a("\n### 5.1 同一口径在**跨窗口重复**上复算 —— 它是稳的还是抽样的产物？\n")
        a(f"在 4 个独立窗口网格上重算上面的 ρ（共同 BPB 区间 [{mr['lo']:.4f}, "
          f"{mr['hi']:.4f}]，取中点 {mr['target']:.4f}）。\n")
        a(f"{'探针':<26}{'口径':<10}{'各重复 ρ':<40}{'跨度':>8}{'同号':>6}")
        for _, d in mr["probes"].items():
            for tag, vals, span, same in (
                ("原始差", d["raw"], d["raw_span"], d["raw_same_sign"]),
                ("扣假象", d["adj"], d["adj_span"], d["adj_same_sign"]),
            ):
                vs = " ".join(f"{v:+.3f}" for v in vals)
                a(f"{d['label'][:24]:<26}{tag:<10}{vs:<40}{span:>8.3f}"
                  f"{'✓' if same else '✗':>6}")
        a("")
        # ⚠️ 两个口径必须**分开判**：混在一起取最大值会让「原始差很脆」把
        #    「扣假象很稳」一起拖下去 —— 而这两个结论恰恰是要区分的。
        raw_worst = max(d["raw_span"] for d in mr["probes"].values())
        adj_worst = max(d["adj_span"] for d in mr["probes"].values())
        raw_same = all(d["raw_same_sign"] for d in mr["probes"].values())
        adj_same = all(d["adj_same_sign"] for d in mr["probes"].values())
        a(f"**原始差口径**：最大跨度 **{raw_worst:.3f}**，"
          f"四个网格{'全部同号' if raw_same else '**出现变号**'}")
        a(f"**扣假象口径**：最大跨度 **{adj_worst:.3f}**，"
          f"四个网格{'全部同号' if adj_same else '**出现变号**'}")
        a("")
        if adj_same and adj_worst <= 0.15:
            a("**判定（扣假象口径）：经得起重抽样。** 四个独立窗口网格全部同号、")
            a("跨度很小 —— **这个口径可以写进论文**。")
        elif adj_same:
            a("**判定（扣假象口径）：方向稳定但跨度偏大** —— 报方向，数值连区间报。")
        else:
            a("⚠️ **判定（扣假象口径）：出现变号，也经不起重抽样。**")
        # 只在原始差**确实大**的时候才说它更脆。0.057 vs 0.000 这种
        # 比值很大但绝对值极小的情形，说「明显更脆」是夸大 ——
        # 比值判据单独用会在这里骗人。
        if (not raw_same) or (raw_worst > 0.15 and raw_worst > adj_worst * 1.5):
            a("")
            a(f"**原始差口径更脆**（跨度 {raw_worst:.3f} vs "
              f"扣假象的 {adj_worst:.3f}）—— 这与 §7 的结论一致：")
            a("原始差里混着字节密度项，而那一项随窗口抽样摆动最大。")
        elif raw_worst > adj_worst:
            a("")
            a(f"（原始差跨度 {raw_worst:.3f} 略大于扣假象的 {adj_worst:.3f}，"
              "但两者都很小 —— 不构成「原始差更脆」的证据。）")
        a("")
        a("⚠️ 这不是「挑一个好看的口径」。判定依据是**重抽样稳定性**，")
        a("   而稳定性是可以测的：经不起重抽样的口径不该写进论文。")
    elif not mr["available"]:
        a("")
        a("（5.1 跳过：数据里没有 probe_curve 轨迹）")
    else:
        # ⚠️ 这条提示原来只写了「没有跨窗口重复键」，而实测（L 档跑到 4/18 时的试跑）
        #    里键是**在的**：真正的原因是**变体不足 3 个**，逐网格 ρ 无从谈起。
        #    一个指错方向的诊断信息比没有诊断更贵 —— 本项目为此绕过好几次远路。
        n_var = len([v for v, rs in groups.items() if rs])
        n_keys = len({k for rs in groups.values() for r in rs
                      for k in (r.get("probe_gaps") or {}) if "_1_" in k or "_2_" in k})
        a("")
        a(f"（5.1 跳过：当前有 {n_var} 个变体、{n_keys} 个带重复后缀的组间差键。"
          f"逐网格 ρ 需要**同时**满足：变体 ≥ 3（才谈得上排序）"
          f"且键里有 `_1_/_2_/_3_` 后缀（`probe_window_reps ≥ 4`）。"
          f"L 档跑到 6 个变体后本节会自动出现。）")

    # ---- 6. 零假设对照：度量零点 ----
    a("\n## 6. 零假设对照（两组文本匹配时，量到多少？）\n")
    cal = control_calibration(groups)
    if not cal["available"]:
        a("**无法标定**：数据里没有 `null_a_minus_null_b`。")
        a("零假设组由 `research/compositional.py` 的配对构造给出，"
          "需要语料里有足够的候选窗口；旧数据（加这一组之前跑的）没有。\n")
    else:
        a("零假设组在**构造上**真实差异为 0（配对保证两组在稀有度与 PMI 上都匹配），")
        a("所以量到的差就是**度量零点偏置 + 噪声** —— 它应当接近 0。\n")
        a("### 6.1 逐变体：实测 vs 公式预测\n")
        a("公式预测只在「两组的 token 密度也不同」时非零；这里的配对把密度也匹配了，")
        a("所以它本该是 0 —— 两列一致说明不了取舍，见 6.3。\n")
        a(f"{'变体':<14}{'实测':>12}{'公式预测':>12}{'差':>12}")
        for v in sorted(cal["measured"]):
            m, p = cal["measured"][v], cal["predicted"][v]
            a(f"{v:<14}{m:>+12.4f}{p:>+12.4f}{m - p:>+12.4f}")

        # ---- 6.2 偏置的结构：它到底毁掉什么 ----
        zv = zero_point_verdict(cal)
        a("")
        a("### 6.2 偏置的结构（会不会扭曲 ρ）\n")
        if not zv["available"] or not zv["axes"]:
            a("算不出结构（缺主轴组间差，或变体不足两个）。")
            a("⚠️ 这不等于「没有偏置」，只是这一节无法判决。")
        else:
            a("⚠️ **先看这一节的局限**：六个分词器评测的是**同一批窗口**、用的是")
            a("   **同一次 A/B 划分**，所以零点偏置主要由共享的文本层抽样决定 ——")
            a("   跨分词器变化**在构造上就是小的**，这个比值容易通过，通过说明不了太多。")
            a("   它仍有用，因为它排除的是「**分词器特有**的那部分偏置」：若某个分词器")
            a("   在被配对偏向的那一半文本上系统性更差，ρ 就会被扭曲。")
            a("   量偏置**不确定性**的是 6.4，不是这里。\n")
            lo = min(zv["offset"].values())
            hi = max(zv["offset"].values())
            a(f"零点偏置跨变体：均值 **{zv['offset_mean']:+.4f}**，"
              f"跨度 **{zv['offset_spread']:.4f}**（{lo:+.4f} ~ {hi:+.4f}）\n")
            a(f"{'主轴探针':<34}{'组间差跨度':>13}{'偏置/信号':>12}")
            for _, ax in zv["axes"].items():
                a(f"{ax['label'][:32]:<34}{ax['gap_spread']:>13.4f}"
                  f"{ax['shift_ratio']:>12.3f}")
            a("")
            a(f"**判定：{zv['note']}。**")
            a(f"（判据 = 零点偏置跨度 ÷ 组间差跨度 = **{zv['worst_ratio']:.3f}**，"
              "小于 0.25 视为近似常数平移 —— 0.25 是**约定**，不是自然常数，"
              "写论文时要连判据一起交代。）")
            if zv["kind"] == "constant":
                a("")
                a("具体后果：第 3、4 节的**绝对差值与符号不可信** —— "
                  "真效应可能整个被一个常数埋掉，")
                a("符号甚至可能翻。但 **Spearman ρ 只看秩序，常数平移不改变它** ——")
                a("所以「哪个分词器更符合成分直觉」这个判决仍然立得住。")
                a("论文必须把这条写出来，而不是假装没有偏置。")
            a("")
            a("⚠️ **本判据有一个隐含假设必须交代**：偏置是在**匹配组**（null_a/null_b）上")
            a("   量到的，这里把它当成同样适用于**未匹配的真实组**。这两者的文本分布")
            a("   不同，偏置未必等量转移 —— 所以结论应表述为「真实组差值里可能混着")
            a("   一个量级达 X 的系统项」，而不是「真实组差值里确实混着 X」。")
            a("   要真正去掉这个假设，需要给零假设组做**多个配对种子**取平均，")
            a("   把「单次掷硬币的实现值」换成期望值。")

        a("")
        a("### 6.3 这一节**不能**裁判什么\n")
        a("⚠️ 它不能裁判第 3、4 节该信哪个口径。配对同时让两组的 token 密度")
        a("   也匹配了（Δ(tokens/byte)≈0），所以预测的假象本来就是 0 —— 两边都是 0")
        a("   说明不了取舍。「扣掉 log2(V)·Δ密度」是个**建模选择**：密度项本来就是")
        a("   BPB 定义的一部分，扣它等于把问题从「端到端压缩」改成「每 token 难度」。")
        a("   两者都成立，但回答的问题不同 —— 论文必须**明确写出用的是哪个**，")
        a("   而不是让读者以为只有一个答案。")
        a("")

        # ---- 6.4 重复配对：那个常数本身准不准 ----
        rr = null_replicate_report(groups)
        a("### 6.4 重复配对：偏置这个**数值**准不准\n")
        if not rr["available"]:
            a(f"**没做重复**（数据里只有 {len(rr['reps'])} 组零假设配对）。")
            a("")
            a("⚠️ 这不是「没问题」，是**这个问题回答不了**。所有分词器共用同一次")
            a("   掷硬币，于是上面 6.2 量到的那个「常数平移」只是一次**实现值**；")
            a("   它是否稳定、有没有误差，这套数据里没有信息。")
            a("   要回答，把 `probe_null_reps` 设成 ≥6 重跑该臂即可 ——")
            a("   探针评测不重训，代价只有 R 倍探针窗口。")
        else:
            a(f"共 {len(rr['reps'])} 组独立配对（配对相同、只重掷硬币）。\n")
            a(f"{'重复':>6}{'全体共用实现值':>16}{'该实现内跨变体跨度':>20}")
            for r in sorted(rr["rep_mean"]):
                vals = [d[r] for d in rr["per_variant"].values() if r in d]
                a(f"{r:>6}{rr['rep_mean'][r]:>+16.4f}{max(vals) - min(vals):>20.4f}")
            a("")
            a(f"跨实现标准差 **{rr['across_rep_std']:.4f}** "
              f"（偏置本身 {rr['pooled_mean']:+.4f}）")
            a(f"实现内跨变体跨度（均值） **{rr['within_rep_spread']:.4f}** "
              f"→ 比值 **{rr['ratio']:.3f}**")
            a("")
            # ---- 这一节真正要回答的那一问 ----
            a(f"**有没有系统性零点偏置？** {len(rr['reps'])} 个独立实现的均值是 "
              f"**{rr['pooled_mean']:+.4f}**，标准误 {rr['sem']:.4f}，"
              f"t = **{rr['t_vs_zero']:.2f}**")
            if rr["systematic"] is True:
                a("→ **有系统性偏置**，其数值可以估计并报告。")
            elif rr["systematic"] is False:
                a("→ **与 0 分不开（|t| < 3）：没有可检出的系统性偏置。**")
                a("")
                a("⚠️ 这直接推翻了单次测量会得出的结论。单次量到的那个数只是")
                a("   **一次实现值**；它离 0 多远并不代表偏置有多大，只代表这一次")
                a("   掷硬币落在哪。任何拿单次零假设测量当「修正量」去扣组间差的做法，")
                a("   都是在拿一次噪声去纠另一次噪声。")
            else:
                a("→ 算不出（重复数不足）。")
            a("")
            a(f"**判定：{rr['note']}。**")
            a("")
            a("⚠️ 这一节与 6.2 回答的是**两个不同的问题**，别互相替代：")
            a("   6.2 问「这个偏置会不会扭曲 ρ」（是常数平移就无害，实测无害）；")
            a("   6.4 问「这个偏置的数值本身可不可引用」（跨实现误差有多大）。")
            a("   前者合格**不能**推出后者合格 —— 一个估不准的常数照样可以是常数。")

    # ---- 7. 交叉组的窗口抽样方差 ----
    cr = crossed_replicate_report(groups)
    a("\n## 7. 交叉组的窗口抽样方差（判决依据有多稳）\n")
    if not cr["available"]:
        a("**没做窗口重复**（数据里没有 ``*_r_minus_*_r`` 形态的交叉键）。")
        a("")
        a("⚠️ 这不是「没问题」，是**判决依据的稳定性从未被量过**。")
        a("   交叉组是确定性极值挑选、没有掷硬币，所以 §6.4 量到的配对方差")
        a("   **不覆盖**它们 —— 它们建立在一批抽出来的候选窗口上，")
        a("   换一批窗口，组间差会动。把 `probe_window_reps` 设成 ≥6 重跑即可。")
    else:
        a("同一套规则、同一套配对方式，只把窗口网格整体错开 R 次。\n")
        for base, d in cr["keys"].items():
            a(f"### {d['label']}（{base}）\n")
            a(f"各变体跨 {len(d['reps'])} 个窗口重复的标准差："
              f"均值 **{d['mean_variant_std']:.4f}**，"
              f"最大 **{d['max_variant_std']:.4f}**\n")
            a(f"{'变体':<14}{'跨重复均值':>13}{'跨重复标准差':>15}  各重复值")
            for v in sorted(d["per_variant"]):
                p = d["per_variant"][v]
                vals = " ".join(f"{x:+.3f}" for x in p["values"])
                a(f"{v:<14}{p['mean']:>+13.4f}{p['std']:>15.4f}  {vals}")
            a("")
            # ---- 名次稳定性：判决真正需要的那个量 ----
            a(f"各变体跨重复标准差均值 **{d['mean_variant_std']:.4f}**；"
              f"**相邻名次的最小间隔仅 {d['min_adjacent_gap']:.4f}**")
            if d["mean_variant_std"] > d["min_adjacent_gap"]:
                a("")
                a(f"⚠️ **噪声比最小名次间隔还大** —— 单看差值，中段名次是不可信的。")
            a("")
            a("但各变体是**一起动**的（共享平移），名次未必跟着动。逐重复名次：\n")
            a(f"{'重复':>5}  {'名次（低→高）':<58}{'ρ vs 均值名次':>14}")
            for r in sorted(d["rank_orders"]):
                order = " < ".join(d["rank_orders"][r])
                a(f"{r:>5}  {order:<58}{d['rank_rhos'].get(r, float('nan')):>+14.3f}")
            if d["rank_rhos"]:
                a("")
                a(f"**最差名次相关 ρ = {d['worst_rank_rho']:+.3f}** —— "
                  + ("名次基本稳定，共享平移在排序里抵消了。"
                     if d["worst_rank_rho"] >= 0.8 else
                     "⚠️ **名次本身就随窗口抽样变** —— 这个判决依据不稳。"))
            a("")
        a("**怎么用它**：这一节的标准差就是「组间差的分辨率」的直接对手。")
        a("若某个变体的跨重复标准差与它和邻居的组间差同量级，那么")
        a("**那个名次差异换一批窗口就会消失** —— 而 §2 的 Welch t 看不见")
        a("这件事，因为 t 只对**训练种子**求方差，窗口抽样是固定住的。")

    # ---- 8. 两个方差来源合并：中段到底分不分得开 ----
    a("\n## 8. 中段的分辨率：种子方差 ⊕ 窗口方差\n")
    if main_groups is None:
        a("**没给主臂**（用 `--main <多 seed 的主臂 jsonl>` 启用）。")
        a("")
        a("⚠️ 单看窗口重复臂会**高估**分辨率：它是「1 个 seed × R 个网格」，")
        a("   同一网格内比较确实消掉了网格位移，但**两个变体的种子差异消不掉** ——")
        a("   它在那里是常数，被算进均值，完全不进跨网格方差。")
        a("   两个来源都真且独立，必须 **SE² = SE_种子² + SE_网格²**。")
    else:
        ct = combined_pairwise_test(main_groups, groups)
        if not ct["available"]:
            a(f"算不出来：{ct.get('reason', '缺数据')}")
        else:
            n_main = max((len(v) for v in main_groups.values()), default=0)
            a(f"种子方差取自主臂（{n_main} run/变体），窗口方差取自本臂的窗口重复。"
              f"两者独立，按平方相加。\n")
            for _, d in ct["probes"].items():
                a(f"### {d['label']} —— 分开 **{d['n_sep']}/{d['n']}**\n")
                a(f"{'对比':<26}{'Δ':>9}{'SE种子':>9}{'SE网格':>9}{'SE合计':>9}"
                  f"{'t':>7}{'网格占比':>9}  判定")
                for r in d["rows"]:
                    a(f"{r['a']+' vs '+r['b']:<26}{r['delta']:>+9.4f}"
                      f"{r['se_seed']:>9.4f}{r['se_grid']:>9.4f}{r['se_total']:>9.4f}"
                      f"{r['t']:>7.2f}{r['grid_share']*100:>8.1f}%  "
                      + ("显著" if r["separated"] else "**分不开**"))
                a("")
                shares = [r["grid_share"] for r in d["rows"]]
                a(f"窗口抽样占**总方差**的比例：中位 **{statistics.median(shares)*100:.0f}%**，"
                  f"最高 **{max(shares)*100:.0f}%**")
                fac = max((r["se_total"] / r["se_seed"] for r in d["rows"]
                           if r["se_seed"] > 0), default=float("nan"))
                a(f"→ 只报种子误差棒的话，最大会**低估 {fac:.1f} 倍**。")
                a("")
            a("⚠️ **对成分探针而言，重抽窗口比重新训练影响更大** —— 这在上面的"
              "「网格占比」一列里。文献里的分词器比较几乎都只报种子误差棒（或"
              "根本不报），那些误差棒是**系统性过窄**的。")
            a("")
            a("**这一节怎么支撑 H2**：看那些「分不开」的对比里，有没有"
              "**BPB 却分得开**的。若有，那么「用 loss 选分词器」会果断选出一个"
              "**成分证据完全沉默**的结论 —— 这正是 H2 预测的失效模式，"
              "而且比「两个排序不同」更强：它不要求成分排序本身可解。")

    a("=" * 92)
    return "\n".join(o)


def main() -> None:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="pilot 判决的审视工具")
    p.add_argument("--results", required=True, help="结果 JSONL")
    p.add_argument("--key", default="val_bpb", help="用于排名的指标（默认 val_bpb）")
    p.add_argument("--main", default=None,
                   help="多 seed 的主臂结果（可逗号分隔多个），用于 §8 的种子方差")
    p.add_argument("--out", default=None, help="同时写入该文件")
    args = p.parse_args()

    groups = load_groups(Path(args.results))
    main_groups = None
    if args.main:
        main_groups = {}
        for part in str(args.main).split(","):
            part = part.strip()
            if not part:
                continue
            for v, rs in load_groups(Path(part)).items():
                main_groups.setdefault(v, []).extend(rs)
        print(f"[pilot_analysis] 主臂 {args.main} → {len(main_groups)} 个变体")
    text = format_report(groups, args.key, main_groups)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"\n已写入 {args.out}")


if __name__ == "__main__":
    main()
