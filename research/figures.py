"""论文图 —— 同样**不许手抄数字**，直接从 `research/results/*.jsonl` 现算。

为什么图和表要放在同一个纪律下
------------------------------
本项目的表格早已全部由 `research/summary_tables.py` 生成，因为「同一个数字的
第二份副本必然过期」。图更危险：图的数字**肉眼无法核对** —— 表里抄错一个数
还能被人发现，图里画错一根柱子不会，而审稿人看图的时间比看表长。

两张图各自承担论文的一个主张：

图 1（granularity–BPB）：两个语料上 BPB 对粒度的曲线，排序**逐字相同**。
    它支撑的是「损失给出的排序很稳，且两个语料一致」—— 也就是核心主张的
    前半句。若两个语料的排序不一致，核心主张就不成立，图 1 是第一个能看出
    这件事的地方。

图 2（resolution）：同一批 pair 上，BPB 的 t 与成分探针的 t 并排，画 t = 3
    的判决线。它支撑的是核心主张的后半句：**在探针沉默的地方，损失在说话**。
    只画两个方差来源合并后的 t（`combined_pairwise_test`），因为只报种子项会
    系统性高估分辨力（S 档实测低估最多 4 倍）。

用法::

    python -m research.figures                    # 写到 paper/figures/
    python -m research.figures --out /tmp/figs
"""

from __future__ import annotations

import argparse
import pathlib
import statistics as st
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")           # 无显示环境（服务器/CI）也必须能出图
import matplotlib.pyplot as plt  # noqa: E402

from console_utf8 import enable_utf8_output  # noqa: E402
from research.aggregate import spearman  # noqa: E402
from research.pilot_analysis import (  # noqa: E402
    combined_pairwise_test,
    granularity,
    load_groups,
    pairwise_significance,
    variant_mean,
)

RESULTS = HERE / "results"

# 探针键 → 英文标签。图要进英文论文，而结果文件里的标签是中文
# （它们同时被中文报告用到，所以不能只改一处）。
PROBE_LABEL = {
    "rare_free_minus_common_free": "rare − common (free)",
    "rare_bound_minus_common_bound": "rare − common (bound)",
}

# 两个语料的臂（与 summary_tables.ARMS 保持一致；这里只取画图需要的）
ARMS = {
    "wiki-330m": {"main": ["pilot-s", "pilot-s2", "pilot-s3", "pilot-s4"],
                  "winrep": "pilot-winrep"},
    "md-mix": {"main": ["pilot-s-md"], "winrep": "pilot-winrep-md"},
}

T_CRIT = 3.0        # 判决线：|t| ≥ 3 视为可分（与 §6 一致）

# L 档（2B token / 110.4M 参数）的臂名与**画图所需的完整度**。
#
# ⚠️ 为什么要求 6 个变体都齐才画：L 档是 4 卡分片跑的，跑到一半时
#    `pilot-l.jsonl` 里可能只有 byte/char。那时把 L 曲线画上去，图上会出现
#    一条**只连了 2 个点**的线 —— 而它与完整的曲线看起来一样可信。
#    表格那边用「未跑完 x/18」的自曝解决了同一件事（见 summary_tables），
#    图没有地方写这种话，所以干脆不画：缺就是缺，不画半条。
L_ARM = "pilot-l"
L_VARIANTS = ("byte", "char", "bpe-4000", "bpe-8000", "bpe-16000", "bpe-32000")


def _merge(names: list[str]) -> dict:
    out: dict = {}
    for n in names:
        for v, rows in load_groups(RESULTS / f"{n}.jsonl").items():
            out.setdefault(v, []).extend(rows)
    return out


def complete_l_tier() -> dict | None:
    """L 档的六个变体都齐了才返回，否则 ``None``（画图用）。"""
    path = RESULTS / f"{L_ARM}.jsonl"
    if not path.is_file():
        return None
    g = load_groups(path)
    if any(v not in g or not g[v] for v in L_VARIANTS):
        return None
    return g


def _granularity_fig():
    """构造图 1（返回 fig/ax，便于测试直接检查标题里的数字）。

    ⚠️ 标题里的数字**必须现算**。第一版把标题手写成
    「极值在 3.4–4.1 bytes/token」—— 而 1.00–4.07 是六个分词器粒度的**跨度**，
    不是极值位置；两个语料的极值粒度还不同（md-mix 的 BPE 压得更狠，
    同一个分词器在它上面的 bytes/token 更高）。手写标题在图上**无法被核对**，
    这正是本项目「所有数字都从结果现算」那条纪律要挡的东西。
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    colours = {"wiki-330m": "#1f77b4", "md-mix": "#d62728"}
    means: dict[str, dict[str, float]] = {}
    for corpus, spec in ARMS.items():
        g = _merge(spec["main"])
        gran = granularity(g)
        mean = variant_mean(g, "val_bpb")
        means[corpus] = mean
        xs = [gran[v] for v in sorted(gran)]
        ys = [mean[v] for v in sorted(gran)]
        err = [st.stdev([r["val_bpb"] for r in g[v]]) if len(g[v]) > 1 else 0.0
               for v in sorted(gran)]
        ax.errorbar(xs, ys, yerr=err, marker="o", capsize=3, lw=1.6,
                    color=colours[corpus], label=f"{corpus} (n={len(g[list(g)[0]])})")
        for v in sorted(gran):
            ax.annotate(v, (gran[v], mean[v]), textcoords="offset points",
                        xytext=(4, 5), fontsize=7.5, color=colours[corpus])

    # L 档：**只有六个变体都齐了才画**（见 complete_l_tier 的说明）。
    # 它与 S 档共用一张图是合理的 —— 这里画的不是「均值」，而是三条各自独立的
    # 曲线，规模是图例里写明的一个维度。表格那边禁止跨规模合并，是因为那里算的是
    # **标量均值**（合并后属于哪个规模说不清）；曲线没有这个问题。
    l_g = complete_l_tier()
    if l_g:
        l_gran = granularity(l_g)
        l_mean = variant_mean(l_g, "val_bpb")
        l_err = [st.stdev([r["val_bpb"] for r in l_g[v]]) if len(l_g[v]) > 1 else 0.0
                 for v in sorted(l_gran)]
        ax.errorbar([l_gran[v] for v in sorted(l_gran)],
                    [l_mean[v] for v in sorted(l_gran)], yerr=l_err,
                    marker="s", ls="--", capsize=3, lw=1.6, color="#2ca02c",
                    label=f"wiki-330m, L tier (n={len(l_g[L_VARIANTS[0]])}, "
                          f"2B tokens)")
        for v in sorted(l_gran):
            ax.annotate(v, (l_gran[v], l_mean[v]), textcoords="offset points",
                        xytext=(4, -13), fontsize=7.5, color="#2ca02c")

    # 下面每一个数字都是现算的，无一来自标题的草稿。
    argmins = {c: min(m, key=lambda v: m[v]) for c, m in means.items()}
    gran_w = granularity(_merge(ARMS["wiki-330m"]["main"]))
    shared = [v for v in means["wiki-330m"] if v in means["md-mix"]]
    rho = spearman([means["wiki-330m"][v] for v in shared],
                   [means["md-mix"][v] for v in shared])
    ax.set_xlabel("granularity (bytes per token, probe text)")
    ax.set_ylabel("validation BPB (bits per byte)")
    title = ("Validation BPB vs granularity\n"
             f"BPB rank agreement between the two corpora: ρ = {rho:.3f} "
             f"over {len(shared)} tokenizers\n"
             f"wiki argmin: {argmins['wiki-330m']} "
             f"({gran_w[argmins['wiki-330m']]:.2f} bytes/token)")
    if l_g:
        # L 档也在图上时，标题必须把「两个语料的 ρ」限定为 S 档 ——
        # 否则那句话会被读成「三条曲线都一致」。
        #
        # ⚠️ 行要短。第一版把 ρ 与 argmin 挤在同一行，渲染出来右边被**截断**了
        #    （「(3.76 by…」）—— 图上的信息被裁掉是看不见的错误：图还在、
        #    那半句话说没就没了。所以这里一行一个信息点，并在测试里查长度。
        title = ("Validation BPB vs granularity\n"
                 f"S tier — rank agreement between the two corpora: ρ = {rho:.3f} "
                 f"over {len(shared)} tokenizers\n"
                 f"S tier — wiki argmin: {argmins['wiki-330m']} "
                 f"({gran_w[argmins['wiki-330m']]:.2f} bytes/token)\n"
                 f"L tier (2B tokens) overlaid — see §6.4 for its reading rules")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=8)
    return fig, ax


def figure_granularity_bpb(out: pathlib.Path) -> pathlib.Path:
    """图 1：BPB 对粒度，两个语料并列。"""
    fig, _ = _granularity_fig()
    fig.tight_layout()
    path = out / "fig1-granularity-bpb.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _resolution_fig():
    """构造图 2（返回 fig/axes，便于测试直接检查标题里的计数）。

    ⚠️ 第一版把标题写成「loss separates, the compositional probe does not」——
    那在 md-mix 上是**假的**：它 15 个 pair 里探针能分开 13–15 个，而 BPB 只分开
    11 个。不对称性在 wiki 上最强、且集中在**排序中段**，而不是「探针什么都分不开」，
    方向还随语料反转。所以标题里的数字全部现算（各分开了几个 pair），误读的余地
    就没了 —— 这也是这张图唯一诚实的画法，因为图的数字**肉眼无法核对**。
    """
    corpora = [c for c in ARMS if (RESULTS / f"{ARMS[c]['main'][0]}.jsonl").is_file()]
    data = {}
    for corpus in corpora:
        spec = ARMS[corpus]
        main = _merge(spec["main"])
        bpb = {f"{p['a']}|{p['b']}": p["t"] for p in pairwise_significance(main)}
        ct = combined_pairwise_test(main, load_groups(RESULTS / f"{spec['winrep']}.jsonl"))
        probes = {k: {(r["a"], r["b"]): r["t"] for r in d["rows"]}
                  for k, d in ct["probes"].items()}
        data[corpus] = (bpb, probes)

    ymax = max([t for bpb, probes in data.values() for t in bpb.values()]
               + [t for _, probes in data.values() for v in probes.values()
                  for t in v.values()]) * 1.08

    fig, axes = plt.subplots(1, len(corpora), figsize=(6.6 * len(corpora), 4.8),
                             squeeze=False, sharey=True)
    for ax, corpus in zip(axes[0], corpora):
        bpb, probes = data[corpus]
        keys = sorted(bpb, key=lambda k: -bpb[k])
        xs = range(len(keys))
        width = 0.8 / (1 + len(probes))
        ax.bar([x - 0.4 + width / 2 for x in xs], [bpb[k] for k in keys],
               width=width, color="#1f77b4", label="BPB (loss)")
        counts = [f"{sum(1 for k in keys if bpb[k] >= T_CRIT)}/{len(keys)}"]
        for i, (pkey, vals) in enumerate(probes.items()):
            ys = []
            for k in keys:
                a, b = k.split("|")
                ys.append(vals.get((a, b), vals.get((b, a), float("nan"))))
            counts.append(f"{sum(1 for y in ys if y >= T_CRIT and y == y)}/{len(ys)}")
            ax.bar([x - 0.4 + width * (1.5 + i) for x in xs], ys, width=width,
                   color=["#ff7f0e", "#2ca02c"][i % 2],
                   label=f"probe: {PROBE_LABEL.get(pkey, pkey)}")
        ax.axhline(T_CRIT, ls="--", lw=1.0, color="k")
        ax.annotate(f"|t| = {T_CRIT:.0f}", (len(keys) - 1, T_CRIT),
                    textcoords="offset points", xytext=(-40, 4), fontsize=8)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([k.replace("|", "\nvs ") for k in keys], rotation=90,
                           fontsize=7)
        ax.set_ylim(0, ymax)
        ax.set_title(
            f"{corpus}: separated pairs at |t| ≥ {T_CRIT:.0f}\n"
            f"loss {counts[0]}   ·   probe {counts[1]} (free)   ·   {counts[2]} (bound)",
            fontsize=9.5,
        )
        if ax is axes[0][0]:
            ax.set_ylabel("|t| of the pair difference")
            ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(
        "Separability at |t| ≥ 3 for the same 15 tokenizer pairs — and the direction "
        "of the disagreement is corpus-dependent\n"
        "(probe: seed + window variance; loss: seed variance only, so the loss bars are "
        "an upper bound on its own sharpness)",
        fontsize=9.5,
    )
    return fig, axes


def figure_resolution(out: pathlib.Path) -> pathlib.Path:
    """图 2：BPB 的 t 与成分探针的 t（两个方差来源合并）并排。"""
    fig, _ = _resolution_fig()
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = out / "fig2-resolution.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="论文图生成器（数字不许手抄）")
    p.add_argument("--out", default=str(PROJECT / "paper" / "figures"))
    args = p.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for fn in (figure_granularity_bpb, figure_resolution):
        path = fn(out)
        print(f"已写入 {path}  ({path.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
