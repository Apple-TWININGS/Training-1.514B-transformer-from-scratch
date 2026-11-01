"""``research/aggregate.py`` —— JSONL 结果 → Markdown 表格（mean ± std）。

论文主表的最小可用形态。多种子、报告方差，是审稿人第 5 条问题
（「几个 seed？方差多大？」）的直接答案。

用法::

    python -m research.aggregate --results research/results/smoke.jsonl \\
        --out research/results/smoke.md
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

from research.jsonl import describe_bad, read_jsonl
from console_utf8 import enable_utf8_output

METRICS = [
    ("val_bpb", "val BPB", "{:.4f}"),
    ("train_bpb", "train BPB", "{:.4f}"),
    ("val_ppl", "val PPL", "{:.1f}"),
    ("non_embedding", "非嵌入参数", "{:,}"),
]


def load(path: Path) -> list[dict]:
    """读取结果 JSONL，**跳过坏行并显式报告**。

    为什么必须容错：``--shard`` 多进程写同一文件、以及抢占式实例被回收，都可能
    留下半行。而聚合这一步正是「跑完才做、且必须成功」的那一步 —— 一行残行
    不该让整批结果作废。但也不能静默丢数据（每个数字都进论文），
    故用 :func:`research.jsonl.describe_bad` 报到 stderr。
    """
    rows, report = read_jsonl(path, require=("run_id", "val_bpb"))
    describe_bad(report)
    return rows


def fmt(mean: float, std: float, pattern: str) -> str:
    if std <= 0:
        return pattern.format(mean)
    # 方差用末位的一半精度表示
    return f"{pattern.format(mean)} ± {pattern.format(std)}"


def main() -> None:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="汇总 JSONL 结果为 Markdown 表")
    p.add_argument("--results", required=True)
    p.add_argument("--out", default=None)
    p.add_argument(
        "--pilot", action="store_true",
        help="额外输出 pilot 判决：整体 BPB 排序与组合性探针排序是否一致（Spearman）",
    )
    args = p.parse_args()

    rows = load(Path(args.results))
    if not rows:
        print("[aggregate] 结果为空")
        return

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r.get("variant", "unnamed")].append(r)

    lines = [
        "# 实验结果汇总",
        "",
        f"- 结果文件：`{Path(args.results).name}`",
        f"- 总 run 数：{len(rows)}",
        "",
        "## 主表（mean ± std，跨 seed）",
        "",
        "| 变体 | seeds | " + " | ".join(label for _, label, _ in METRICS)
        + " | 卡时/run | ¥/run |",
        "|---|---|" + "---|" * (len(METRICS) + 2),
    ]

    for name in sorted(groups):
        rs = groups[name]
        cells = []
        for key, _, pattern in METRICS:
            if key == "non_embedding":
                vals = [float(r["params"]["non_embedding"]) for r in rs]
                # 参数量不是随机量，不报方差
                cells.append(pattern.format(statistics.fmean(vals)))
            else:
                vals = [float(r[key]) for r in rs]
                std = statistics.stdev(vals) if len(vals) > 1 else 0.0
                cells.append(fmt(statistics.fmean(vals), std, pattern))
        gh = statistics.fmean(float(r["gpu_hours_est"]) for r in rs)
        cny = statistics.fmean(float(r["cost_cny_est"]) for r in rs)
        lines.append(
            f"| {name} | {len(rs)} | " + " | ".join(cells) + f" | {gh:.2f} | {cny:.2f} |"
        )

    lines += [
        "",
        "> **不要用 PPL 跨分词器比较**——PPL 是 per-token 量，词表变化即语义变化。",
        "> 主结论一律以 BPB 为准（见 `research/bpb.py` 的说明）。",
        "",
    ]

    if args.pilot:
        lines += pilot_verdict(groups)

    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\n[aggregate] 已写入 {args.out}")


# ---------------------------------------------------------------------------
# Pilot 判决：两个排序是否一致？
# ---------------------------------------------------------------------------
def _average_ranks(values: list[float]) -> list[float]:
    """升序排名，并列取平均秩（Spearman 的标准处理）。秩从 1 开始。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman 秩相关。不依赖 scipy，避免为一行计算加一个重依赖。"""
    if len(a) != len(b) or len(a) < 2:
        return float("nan")
    ra, rb = _average_ranks(a), _average_ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db) if da > 0 and db > 0 else float("nan")


def _gap(row: dict, key: str) -> float:
    """取一条记录的某个组间差。缺失或非数值一律返回 nan（下游会跳过）。"""
    v = (row.get("probe_gaps") or {}).get(key)
    if v is None:
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def pilot_verdict(groups: dict) -> list[str]:
    """把「BPB 排序 vs 组合性排序」的一致程度算出来。

    判决逻辑：把每个分词器按
      (a) 整体 val_bpb（越低越好）
      (b) 各探针的组间差（**越小越好** —— 只要求细粒度在组合性文本上的劣势更小）
    分别排名，再看两个排名的 Spearman 相关。

    - ρ ≈ +1：**两个排序一致 → 论文的核心主张不成立**，应当换方向。
    - ρ ≈ 0 或为负：两个排序不一致 → 核心发现成立，值得投入 L/XL。

    ⚠️ 为什么判决**以交叉组（主轴）为准**，而不是只看单轴组
    ------------------------------------------------------
    单轴组（只按稀有度、只按词长）是最顺手的反驳入口：审稿人可以说
    「细粒度分词在这些组的 BPB 劣势更小，只是因为它背下了更多 n-gram，
    跟组合能力无关」。这个反驳**无法用单轴数据排除**。

    交叉组就是为了堵死它而设计的：先在训练语料 bigram 的 PMI 中位数处把
    「自由组合 / 固定搭配」切开，**再在每一半内部**取稀有与常见的极端。
    于是两组的 n-gram 覆盖度被拉到同一水平，剩下的差只能归给组合能力。

    所以这里把交叉组列为**主轴（判决依据）**，单轴组作**副轴**一并打印
    供对照，但不参与结论。
    """
    names = [n for n in sorted(groups) if groups[n]]
    if len(names) < 3:
        return ["", "## Pilot 判决", "", f"（只有 {len(names)} 个变体，无法做排序比较）", ""]

    def mean_of(rs, fn):
        vals = [fn(r) for r in rs]
        vals = [v for v in vals if v == v]  # 去掉 nan
        return statistics.fmean(vals) if vals else float("nan")

    overall = [mean_of(groups[n], lambda r: float(r["val_bpb"])) for n in names]

    # 键名、中文标签、主轴/副轴的划分 —— 全部来自 runner.py 的唯一来源，
    # 不在这里另抄一份（抄一份就会两处各自演化，而判决依据错位是查不出来的）。
    from research.runner import CROSSED_GAP_KEYS, GAP_LABELS, SINGLE_AXIS_GAP_KEYS

    primary = [(k, GAP_LABELS[k]) for k in CROSSED_GAP_KEYS]
    secondary = [(k, GAP_LABELS[k]) for k in SINGLE_AXIS_GAP_KEYS]
    all_keys = primary + secondary

    out = [
        "",
        "## Pilot 判决：BPB 排序 vs 组合性排序是否一致？",
        "",
        "指标说明：**组间差越小越好** —— 细粒度分词若保留字符级信息，它在组合性文本上的",
        "BPB 劣势应当更小。整体 BPB 越低越好。两者排序若一致，说明「靠 loss 选分词器」成立。",
        "",
        "**主轴是前两列（交叉组）**：它们把 n-gram 覆盖度控制住了，是唯一能挡住",
        "「细粒度只是背下了更多 n-gram」这句反驳的证据。后三列是单轴组，混杂了两个来源，",
        "只作对照，**不作为判决依据**。",
        "",
        "| 分词器 | val BPB ↓ | " + " | ".join(f"{label} ↓" for _, label in all_keys) + " |",
        "|---|---|" + "---|" * len(all_keys),
    ]

    table: dict[str, list[float]] = {k: [] for k, _ in all_keys}
    for i, n in enumerate(names):
        cells = [f"{overall[i]:.4f}"]
        for k, _ in all_keys:
            v = mean_of(groups[n], lambda r, kk=k: _gap(r, kk))
            table[k].append(v)
            cells.append(f"{v:+.4f}" if v == v else "—")
        out.append(f"| {n} | " + " | ".join(cells) + " |")

    def rank_of(key: str) -> float:
        vals = table[key]
        if any(v != v for v in vals):
            return float("nan")
        return spearman(overall, vals)

    out += ["", "### 主轴（判决依据）：交叉组", ""]
    primary_rhos: list[float] = []
    for key, label in primary:
        rho = rank_of(key)
        primary_rhos.append(rho)
        if rho != rho:
            out.append(f"- `{key}`（{label}）：**有缺失值，无法计算** —— 该探针不参与裁决")
            continue
        if rho >= 0.7:
            verdict = "**一致** → 该探针不支持「两个排序不一致」"
        elif rho <= 0.3:
            verdict = "**不一致** → 支持核心主张"
        else:
            verdict = "中间地带 → 证据不足"
        out.append(f"- `{key}`（{label}）：Spearman ρ = **{rho:+.3f}**  {verdict}")

    out += ["", "### 副轴（仅对照，不参与结论）：单轴组", ""]
    for key, label in secondary:
        rho = rank_of(key)
        if rho != rho:
            out.append(f"- `{key}`（{label}）：有缺失值，跳过")
        else:
            out.append(f"- `{key}`（{label}）：Spearman ρ = **{rho:+.3f}**")

    # ---- 汇总裁决：只看主轴 ----
    usable = [r for r in primary_rhos if r == r]
    out += ["", "### 汇总裁决", ""]
    if not usable:
        out.append(
            "⚠️ 主轴全部无法计算 —— **没有有效裁决**。\n"
            "先确认探针真的跑出来了：`probe_gaps` 里应该有 "
            "`rare_free_minus_common_free` 与 `rare_bound_minus_common_bound`。"
        )
    elif all(r >= 0.7 for r in usable):
        out.append(
            "⛔ **主轴全部显示一致 → 核心主张不成立。**\n\n"
            "正确的动作是**换方向，而不是加大算力**。"
        )
    elif all(r <= 0.3 for r in usable):
        out.append("✅ **主轴全部显示不一致 → 核心发现成立，值得补基线并投会议。**")
    else:
        out.append(
            "⚠️ **主轴结论不一致（有的一致、有的不一致）** —— 证据不足，不要据此下结论。\n"
            "先看是哪个探针不一致、以及那个探针本身是否可靠。"
        )

    out += [
        "",
        "> ⚠️ **只有 3 个 seed 时，ρ 的估计极不稳定。** 这里只用于判断「值不值得继续投入」，",
        "> 不作为论文结论。论文里的结论需要主实验规模 + 正式统计检验。",
        "",
    ]
    # 结论只在「汇总裁决」一节里说一次。
    # 早先这里还有一句「若主轴全部显示一致，则核心主张不成立…」——
    # 它**恒被打印**，于是无论实际裁决是什么，文档里都会出现「核心主张不成立」
    # 这几个字，既冗余又会让人误读（测试里就先被它绊了一次）。
    return out


if __name__ == "__main__":
    main()
