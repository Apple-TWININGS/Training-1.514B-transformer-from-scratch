"""论文表格生成器 —— **所有进论文的数字都从这里出，不许手抄**。

为什么单独做一个
----------------
这个仓库已经因为「同一个数字存在多份副本」被坑过多次：
成本表的手抄副本让另一位读者以为 pilot 需要 7.8 卡时（实际 140），
压缩率表的手抄副本系统性偏低约 2%。论文里的数字更甚 —— 一旦抄错，
**没有任何测试会发现**，而它会一路进到投稿版。

所以：论文的每张表都由本模块从 `research/results/*.jsonl` 现算现出。
写稿时引用输出，不引用记忆。

用法::

    python -m research.summary_tables            # 全部
    python -m research.summary_tables --out paper/tables.md
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics as st
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research.aggregate import spearman  # noqa: E402
from research.pilot_analysis import (  # noqa: E402
    combined_pairwise_test,
    control_calibration,
    crossed_replicate_report,
    density_gap,
    effective_sample_gain,
    floor_gap,
    granularity,
    load_groups,
    matched_bpb_table,
    null_replicate_report,
    pairwise_significance,
    rho_table,
    variant_mean,
)
from console_utf8 import enable_utf8_output

RESULTS = HERE / "results"

# 每个语料由哪些臂组成。改这里就能改论文的表，不需要改代码逻辑。
#
# ⚠️ `main` 与 `curve` **必须分开**：
#   `main`   —— 所有跑过的 arm，用于 BPB 均值与训练末尾的组间差；
#   `curve`  —— **有 probe_curve 的** arm，用于匹配 BPB 那一张表。
# 实测 `pilot-s` 的 probe_curve 是空的（沿途每点测探针是 pilot-s2 才加的功能），
# 把它并进 curve 会让 `common_bpb_range` 返回 nan、整张表变成「—」——
# 而那是**静默**的：表还在，只是所有数字都成了破折号。
ARMS = {
    "wiki-330m": {
        # pilot-s4（seeds 9–19）是种子加固臂：同一份 pilot-s.yaml，与老臂的**训练
        # 路径逐字相同**（只有 run_id/成本字段与 docstring 变过），把每变体从 9 run
        # 补到 20。合并后 S 档第 1/第 2 名互换，而那一对 Δ=0.0019 BPB —— 在 0.02 的
        # 噪声底之下，读作「并列」而非「换了个赢家」。详见 runbook §6.8。
        "main": ["pilot-s", "pilot-s2", "pilot-s3", "pilot-s4"],
        "curve": ["pilot-s2", "pilot-s3", "pilot-s4"],
        "winrep": "pilot-winrep",
        "bigprobe": "pilot-bigprobe",
        "nullrep": "pilot-nullrep",
        "nullcal": "pilot-nullcal",
        "chars": 330_001_322,
        "version": "3b93269852cf",
    },
    "md-mix": {
        "main": ["pilot-s-md"],
        "curve": ["pilot-s-md"],
        "winrep": "pilot-winrep-md",
        "bigprobe": "pilot-bigprobe-md",
        "nullrep": "pilot-nullrep-md",
        "nullcal": None,
        "chars": 320_935_452,
        "version": "361db26e9943",
    },
}


def _load(name: str) -> dict:
    return load_groups(RESULTS / f"{name}.jsonl")


def _merge(names: list[str]) -> dict:
    out: dict = {}
    for n in names:
        for g, rs in _load(n).items():
            out.setdefault(g, []).extend(rs)
    return out


def _f(x: float, nd: int = 4) -> str:
    return "—" if x != x else f"{x:.{nd}f}"


def _signed(x: float, nd: int = 4) -> str:
    return "—" if x != x else f"{x:+.{nd}f}"


def _granularity_row(main: dict, corpus: str) -> dict[str, float]:
    return granularity(main)


def table_corpora() -> str:
    L = ["## Table 1 — Corpora", "",
         "| Corpus | Domains | Characters | `corpus_version` | Documents |",
         "|---|---|---:|---|---:|"]
    L.append(f"| `wiki-330m` | 1 (encyclopaedic) | {ARMS['wiki-330m']['chars']:,} | "
             f"`{ARMS['wiki-330m']['version']}` | — |")
    L.append(f"| `md-mix` | 8, 12.5% each | {ARMS['md-mix']['chars']:,} | "
             f"`{ARMS['md-mix']['version']}` | 80,761 |")
    L += ["", "`md-mix` domains: book / code / finance / gov / law / news / paper / wiki.",
          "Character-balanced, **not** document-balanced: the same 40M characters are",
          "301 `finance` documents and 15,198 `law` documents.", ""]
    return "\n".join(L)


def table_granularity() -> str:
    L = ["## Table 2 — Tokenizers: granularity and repetition", "",
         "| Tokenizer | Vocab | bytes/token (wiki) | bytes/token (md-mix) | corpus tokens (wiki) | epochs @2B |",
         "|---|---:|---:|---:|---:|---:|"]
    g_w = _granularity_row(_merge(ARMS["wiki-330m"]["main"]), "wiki-330m")
    g_m = _granularity_row(_merge(ARMS["md-mix"]["main"]), "md-mix")
    voc = {"byte": 257, "char": 23316, "bpe-4000": 4000, "bpe-8000": 8000,
           "bpe-16000": 16000, "bpe-32000": 32000}
    tok_w = {"byte": 840_308_359, "char": 330_337_950, "bpe-4000": 285_489_243,
             "bpe-8000": 252_790_961, "bpe-16000": 229_096_344,
             "bpe-32000": 210_426_807}
    for v in ("byte", "char", "bpe-4000", "bpe-8000", "bpe-16000", "bpe-32000"):
        # epochs = 预算 token 数 ÷ 该分词器在语料里的总 token 数。
        # ⚠️ 别写反：840,308,359 tokens 只够 2B/840M = 2.38 个 epoch，
        #    不是 840M/2B = 0.42。反着写会得到「最粗的分词器 epoch 最少」，
        #    而那正好把本节要讲的那个混淆项的**方向**搞反。
        ep = 2e9 / tok_w[v]
        L.append(f"| `{v}` | {voc[v]:,} | {_f(g_w.get(v, float('nan')), 2)} | "
                 f"{_f(g_m.get(v, float('nan')), 2)} | {tok_w[v]:,} | {ep:.2f} |")
    L += ["", "> The **finest tokenizer gets the fewest epochs** (byte 2.38 vs bpe-32000 9.50),",
          "> so repetition count is correlated with granularity — pointing the opposite way",
          "> from the granularity axis. This is a confound the equal-token protocol creates;",
          "> the overfit diagnostic is its guard.", ""]
    return "\n".join(L)


def table_bpb() -> str:
    w = _merge(ARMS["wiki-330m"]["main"])
    m = _merge(ARMS["md-mix"]["main"])
    # ⚠️ n 必须现算。补种子前这里写死 `n=9`，那是同一件事的第二份副本 ——
    #    补种子之后它**不会报错**，只会印出一个属于旧数据集的列标题。
    nw, nm = len(next(iter(w.values()))), len(next(iter(m.values())))
    L = ["## Table 3 — Bits per byte at the end of training (S tier)", "",
         f"| Tokenizer | wiki-330m (n={nw}) | md-mix (n={nm}) | Δ |", "|---|---:|---:|---:|"]
    wm, mm = variant_mean(w, "val_bpb"), variant_mean(m, "val_bpb")
    for v in sorted(wm, key=lambda k: wm[k]):
        dw = st.stdev([r["val_bpb"] for r in w[v]]) if len(w[v]) > 1 else float("nan")
        dm = st.stdev([r["val_bpb"] for r in m[v]]) if len(m[v]) > 1 else float("nan")
        L.append(f"| `{v}` | {_f(wm[v])} ± {_f(dw)} | {_f(mm[v])} ± {_f(dm)} | "
                 f"{_signed(mm[v] - wm[v])} |")
    L += ["", "> S tier: 10.6M non-embedding parameters, 164M tokens; every tokenizer is",
          "> still learning when training stops (LR-normalised convergence ratio 0.42–0.87).",
          "> **None of these is a paper number.**", ""]
    return "\n".join(L)


def table_bpb_pairs() -> str:
    w = _merge(ARMS["wiki-330m"]["main"])
    nw = len(next(iter(w.values())))
    L = [f"## Table 4 — Which BPB differences are separable (wiki-330m, n={nw})", "",
         "| Pair | Δ | SE | t | verdict |", "|---|---:|---:|---:|---|"]
    for p in pairwise_significance(w):
        L.append(f"| `{p['a']}` vs `{p['b']}` | {_signed(p['delta'])} | "
                 f"{_f(p['se'])} | {_f(p['t'], 2)} | "
                 + ("separated" if p["significant"] else "**tied**") + " |")
    L.append("")
    return "\n".join(L)


def table_conventions() -> str:
    L = ["## Table 5 — ρ between the BPB ranking and the compositional ranking", "",
         "Three defensible accounting conventions, reported because they disagree.", "",
         "⚠️ These are the **generated** values. An earlier revision of the prose docs",
         "quoted `+0.886 / +0.486 / −0.600` for wiki `rare_free`; no result file in this",
         "repository produces those numbers. The prose was wrong, not the table.", ""]
    for cname in ("wiki-330m", "md-mix"):
        g = _merge(ARMS[cname]["main"])
        rows = rho_table(g)
        n0 = len(next(iter(g.values())))
        L += [f"**{cname}** (n={n0} per tokenizer)", "",
              "| Probe | raw gap | minus density artefact | divided by BPB |",
              "|---|---:|---:|---:|"]
        for r in rows:
            if r.get("missing"):
                continue
            m = r["modes"]
            L.append(f"| {r['label']} | {_signed(m['raw']['all'], 3)} | "
                     f"{_signed(m['adjusted']['all'], 3)} | "
                     f"{_signed(m['normalized']['all'], 3)} |")
        L.append("")
    return "\n".join(L)


def table_matched() -> str:
    L = ["## Table 6 — Matched-BPB comparison: ρ of the gap against **granularity**", "",
         "All six tokenizers interpolated to the same overall BPB, so language-modelling",
         "quality is held fixed and only granularity varies.", ""]
    for cname in ("wiki-330m", "md-mix"):
        # ⚠️ 用 curve 子集而不是 main：pilot-s 的 probe_curve 是空的，
        #    并进来会让共同 BPB 区间变成 nan（整张表静默变破折号）。
        g = _merge(ARMS[cname]["curve"])
        from research.pilot_analysis import common_bpb_range
        lo, hi = common_bpb_range(g)
        tgt = (lo + hi) / 2
        tbl = matched_bpb_table(g, tgt)
        n0 = len(next(iter(g.values())))
        L += [f"**{cname}** — n={n0} per tokenizer, common BPB range "
              f"[{_f(lo)}, {_f(hi)}], target {_f(tgt)}", "",
              "| Probe | ρ(raw, granularity) | ρ(density-corrected, granularity) |",
              "|---|---:|---:|"]
        for k, d in tbl.get("probes", {}).items():
            L.append(f"| {k} | {_signed(d.get('rho_raw_vs_granularity', float('nan')), 3)} | "
                     f"{_signed(d.get('rho_adjusted_vs_granularity', float('nan')), 3)} |")
        L.append("")
    return "\n".join(L)


def table_density() -> str:
    L = ["## Table 7 — The byte-density artefact as a share of the measured gap", "",
         "| Corpus | Tokenizer | rare_free | rare_bound |", "|---|---|---:|---:|"]
    for cname in ("wiki-330m", "md-mix"):
        rows = _merge(ARMS[cname]["main"])
        for v in ("byte", "char", "bpe-4000", "bpe-8000", "bpe-16000", "bpe-32000"):
            if v not in rows:
                continue
            r = rows[v][0]
            out = []
            for k in ("rare_free_minus_common_free", "rare_bound_minus_common_bound"):
                # ⚠️ 用**绝对值之比**，与 rho_table 的 floor_share 保持一致。
                #    写成带符号的比值会让 char 那行变成负数 —— 而「假象占比为负」
                #    没有意义（假象的幅度不可能小于 0，只是方向与真实差相反）。
                gv = r["probe_gaps"].get(k)
                gv = 0.0 if gv is None or gv != gv else gv
                art = floor_gap(r, k)
                out.append(100 * abs(art) / abs(gv) if gv else float("nan"))
            L.append(f"| {cname} | `{v}` | {_f(out[0], 1)}% | {_f(out[1], 1)}% |")
    L += ["", "> For BPE the artefact is **larger than the effect being measured**. `byte` is",
          "> exactly 0 by construction (one token = one byte). `char` is small but",
          "> *opposite in sign* to the BPE family, which is why the artefact does not simply",
          "> inflate every gap. The main table reports the density-corrected convention for",
          "> exactly this reason — see Table 11 for why that convention is the one that",
          "> survives resampling.", ""]
    return "\n".join(L)


def table_null() -> str:
    L = ["## Table 8 — Null-hypothesis control: is there a systematic zero point?", "",
         "| Corpus | Single pairing | Mean over 8 pairings | SE | t vs 0 | Verdict |",
         "|---|---:|---:|---:|---:|---|"]
    for cname in ("wiki-330m", "md-mix"):
        g = _load(ARMS[cname]["nullrep"])
        rr = null_replicate_report(g)
        cal = control_calibration(g)
        single = st.fmean(cal["measured"].values()) if cal.get("available") else float("nan")
        L.append(f"| {cname} | {_signed(single)} | {_signed(rr['pooled_mean'])} | "
                 f"{_f(rr['sem'])} | {_f(rr['t_vs_zero'], 2)} | "
                 + ("**systematic**" if rr["systematic"] else "indistinguishable from 0")
                 + " |")
    L += ["", "> Both corpora are indistinguishable from zero. The single-pairing values",
          "> (−0.035 and −0.180) were **realizations of a zero-mean, high-variance quantity**,",
          "> not biases. Anyone quoting one of them as a correction is correcting noise",
          "> with noise.", ""]
    return "\n".join(L)


def table_window_variance() -> str:
    L = ["## Table 9 — Window-sampling variance of the crossed probe groups", "",
         "| Corpus | Probe | σ across grids | smallest rank gap | σ / gap | rank ρ vs mean |",
         "|---|---|---:|---:|---:|---|"]
    for cname in ("wiki-330m", "md-mix"):
        g = _load(ARMS[cname]["winrep"])
        cr = crossed_replicate_report(g)
        for _, d in cr["keys"].items():
            L.append(f"| {cname} | {d['label']} | {_f(d['mean_variant_std'])} | "
                     f"{_f(d['min_adjacent_gap'])} | "
                     f"{d['mean_variant_std'] / d['min_adjacent_gap']:.1f}× | "
                     f"{_f(min(d['rank_rhos'].values()), 3)} – "
                     f"{_f(max(d['rank_rhos'].values()), 3)} |")
    L.append("")
    return "\n".join(L)


def table_separability() -> str:
    L = ["## Table 10 — Separability with **both** variance sources combined", "",
         "SE² = SE²_seed + SE²_grid. Reporting only the seed term (as the tokenizer-",
         "comparison literature does) understates the error bar.", ""]
    for cname in ("wiki-330m", "md-mix"):
        main = _merge(ARMS[cname]["main"])
        wr = _load(ARMS[cname]["winrep"])
        ct = combined_pairwise_test(main, wr)
        L += [f"**{cname}**", "",
              "| Probe | separated | window share of variance (median – max) | worst underestimate |",
              "|---|---:|---|---:|"]
        for _, d in ct["probes"].items():
            shares = [r["grid_share"] for r in d["rows"]]
            fac = max((r["se_total"] / r["se_seed"] for r in d["rows"] if r["se_seed"] > 0),
                      default=float("nan"))
            L.append(f"| {d['label']} | **{d['n_sep']}/{d['n']}** | "
                     f"{st.median(shares)*100:.0f}% – {max(shares)*100:.0f}% | {fac:.1f}× |")
        L.append("")
    return "\n".join(L)


#: L 档的窗口方差产物（`python -m research.eval_windows ... --out` 写出）。
EVALWIN_L = "pilot-l-evalwindows.json"


def table_l_window_correction() -> str:
    """Table 15 —— 把**窗口项**加进 L 档的两两比较后，还剩几对分得开。

    为什么这张表必须生成而不是手抄：正文 §6.1.1 与 §6.4 都引用「3/15 降到 2/15」
    这个说法，而它是 15 个 t 值的结论。手抄一个 t 值就会在有人重跑 eval_windows 之后
    悄悄过期 —— 本项目已经因为「数字是真的、但属于另一条臂」栽过三次，所以凡是
    正文里出现的数，都得有一个生成器能重新算出来。

    ⚠️ **「3/15」属于 n=3 的臂**：产物是 seed-0 的 6 个 checkpoint，且种子项取自
    3-seed 的主臂。种子加固臂（`pilot-l-s2`）**没有**对应的窗口修正 —— 表 12 在
    n=5 下的判词因此只有 seed-only 误差棒（0/15）。把两个数并排引用之前先看这一段。

    ⚠️ 这张表**只在产物存在时**才有内容。产物是 gitignore 的（它依赖 checkpoint +
    语料产物），所以缺文件时给出的是「怎么把它生成出来」，而不是一个空表。
    """
    p = RESULTS / EVALWIN_L
    L = ["## Table 15 — L tier: which BPB distinctions survive their own evaluation noise?", "",
         "`python -m research.eval_windows`: the same six checkpoints re-evaluated on 8 "
         "independent window grids of 64 windows at the same *text* positions. The reported "
         "BPB uses one fixed grid, so this term is inside every comparison and outside every "
         "error bar the results file reports.", ""]
    if not p.is_file():
        L += [f"（`research/results/{EVALWIN_L}` 不存在。生成它需要**六个 checkpoint** 与 "
              f"**val 分片 + 分词产物**，然后：`python -m research.eval_windows "
              f"--results research/results/pilot-l.jsonl --corpus corpus/wiki-330m "
              f"--sets 8 --windows 64 --out research/results/{EVALWIN_L}`）", ""]
        return "\n".join(L)

    d = json.loads(p.read_text(encoding="utf-8"))
    L += [f"Window grids: {d['sets']} × {d['windows']} windows × seq_len {d['seq_len']}, "
          f"seed {d['seed']}.", "",
          "| Variant | BPB in the results | mean over grids | SD across grids |",
          "|---|---:|---:|---:|"]
    for v in sorted(d["per_variant"]):
        e = d["per_variant"][v]
        L.append(f"| `{v}` | {_f(d['reported'][v])} | {_f(e['mean'])} | "
                 f"{_f(e['sd_across_sets'])} |")

    rows = [(k, v) for k, v in d["corrected_pair_tests"].items() if v.get("available")]
    rows.sort(key=lambda kv: -abs(kv[1]["t_with_window"]))
    sep_seed = sum(1 for _, v in rows if abs(v["t_seed_only"]) >= 3.0)
    sep_win = sum(1 for _, v in rows if abs(v["t_with_window"]) >= 3.0)
    infl = [v["inflation"] for _, v in rows]
    L += ["", f"Pairs: **{len(rows)}**. Clearing |t| ≥ 3.0: **{sep_seed}** on seed-only error "
          f"bars, **{sep_win}** once the window term is added. Inflation "
          f"{_f(min(infl), 2)}–{_f(max(infl), 2)}× (median {_f(st.median(infl), 2)}×).", "",
          f"> ⚠️ **This table belongs to the n=3 arm and cannot be carried over to n={L_SEEDS}.** "
          "The artifact was produced from **6 checkpoints — one per variant, seed 0** — and "
          "its paired window term is combined above with the *3-seed* main arm. The "
          "seed-hardened arm (`pilot-l-s2`, seeds 3/4) therefore has **no** window-corrected "
          "count at all: producing one needs `research.eval_windows` re-run over the "
          "remaining checkpoints plus the tokenized corpus, i.e. the training machine. "
          f"For the n={L_SEEDS} verdicts in Table 12 the window term is **missing, not zero** "
          "— which is why those are quoted on seed-only bars and labelled an upper bound on "
          "resolution.", "",
          "| Pair | Δ | t (seed only) | t (seed ⊕ window) | inflation |",
          "|---|---:|---:|---:|---:|"]
    for k, v in rows:
        a, b = k.split("|")
        L.append(f"| `{a}` vs `{b}` | {_signed(v['delta'])} | {_f(v['t_seed_only'], 2)} | "
                 f"**{_f(v['t_with_window'], 2)}** | {_f(v['inflation'], 2)}× |")
    L += ["", "> ⚠️ The correction is **pair-dependent**, not a constant: it is largest where "
          "one of the two variants has a small seed SD (`byte`, `char`, `bpe-32000`) and "
          "negligible where seed variance already dominates. A single 'typical' inflation "
          "factor would be wrong for both ends.", ""]
    return "\n".join(L)


def table_budget() -> str:
    L = ["## Table 11 — Does quadrupling the probe budget help?", "",
         "| Corpus | Probe | separated n=32 | separated n=128 | SE ratio (obs) | SE ratio (if independent) | effective sample gain |",
         "|---|---|---:|---:|---:|---:|---:|"]
    res = {}
    for cname in ("wiki-330m", "md-mix"):
        main = _merge(ARMS[cname]["main"])
        c32 = combined_pairwise_test(main, _load(ARMS[cname]["winrep"]))
        c128 = combined_pairwise_test(main, _load(ARMS[cname]["bigprobe"]))
        for base in c32["probes"]:
            if base not in c128["probes"]:
                continue
            d32, d128 = c32["probes"][base], c128["probes"][base]
            # 同一对上的 SE 均值之比
            g32 = {(r["a"], r["b"]): r for r in d32["rows"]}
            g128 = {(r["a"], r["b"]): r for r in d128["rows"]}
            common = [k for k in g32 if k in g128]
            se32 = st.fmean([g32[k]["se_grid"] for k in common])
            se128 = st.fmean([g128[k]["se_grid"] for k in common])
            gain = effective_sample_gain(se32, se128, 4.0)
            res.setdefault(cname, []).append((d32, d128, se32, se128, gain))
            L.append(f"| {cname} | {'free' if 'free' in base else 'bound'} | "
                     f"{d32['n_sep']}/{d32['n']} | {d128['n_sep']}/{d128['n']} | "
                     f"{gain['observed_ratio']:.3f} | {gain['expected_ratio']:.3f} | "
                     f"**{gain['n_eff_gain']:.2f}×** |")
    L += ["", "> If the windows inside a group were independent samples, quadrupling the",
          "> budget would cut the standard error to 0.50×. It does not: the extreme windows",
          "> cluster in the same rare-character regions, so extra windows re-average the same",
          "> text structures.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# L 档：同一套协议、同一个语料，规模放大 8 倍
# ---------------------------------------------------------------------------
# ⚠️ L 档**绝不能并进上面的 `main`**。S 档是 10.6M 非嵌入参数 / 164M token，
#    L 档是 85.1M / 2.0B。把两者并成一个「BPB 均值」，那个均值属于哪个规模
#    都说不清 —— 而表里完全看不出来：数字照样是数字，排序照样是排序。
#    这正是本文件开头警告的那类错误（同一件事有多份含义不同的副本）。
L_ARM = "pilot-l"
#: L 档的两个臂：主臂（seed 0/1/2）与**种子加固臂**（seed 3/4）。
#: ⚠️ 只读主臂会得到一个 n=3 的 L 档，而它的判词与 n=5 **相反**：
#: 15 对里 3 对「可分」→ 0 对。多出来的那 3 对全是 `byte` 的种子运气 ——
#: `byte` 的 σ 从 0.0345 涨到 0.2516，因为 seed 3 那一个 run 涨了 +0.2404 BPB。
#: 两个臂是同一条协议上的同一种 run，只有 seed 不同，所以必须合并后再判。
L_ARMS = (L_ARM, "pilot-l-s2")
L_VARIANTS = ("byte", "char", "bpe-4000", "bpe-8000", "bpe-16000", "bpe-32000")
L_SEEDS = 5
L_EXPECTED_ROWS = len(L_VARIANTS) * L_SEEDS


def _l_rows() -> dict:
    """L 档两个臂合并后的 ``{变体: [run, ...]}``（每变体 n=5）。

    ⚠️ 缺哪个臂就少哪个臂的 run，且 `_incomplete_note` 会照着
    `L_EXPECTED_ROWS = 30` 把缺口喊出来 —— 于是「只读到一个臂」
    不会被静默当成一个完整的 L 档。按 `run_id` 去重后拼接：
    两个臂的 seed 不重叠，重复只可能来自分片重启，那时应该被看见。
    """
    groups: dict[str, list[dict]] = {}
    seen: set[str] = set()
    for arm in L_ARMS:
        path = RESULTS / f"{arm}.jsonl"
        if not path.is_file():
            continue
        for variant, rows in load_groups(path).items():
            for r in rows:
                rid = str(r.get("run_id"))
                if rid in seen:
                    continue
                seen.add(rid)
                groups.setdefault(variant, []).append(r)
    for rows in groups.values():
        rows.sort(key=lambda r: int(r.get("seed", 0)))
    return groups


def _incomplete_note(g: dict) -> list[str]:
    """L 档没跑完时的**显式**警告。

    为什么不干脆不输出：一张跑了一半的表和一张跑完的表**看起来一模一样** ——
    排序完整、误差棒正常、没有任何可疑之处。读的人没有任何线索去怀疑它。
    所以「未完成」必须由生成器自己写进表里，而不是靠读的人记得去数 run。
    """
    n = sum(len(rs) for rs in g.values())
    if n >= L_EXPECTED_ROWS:
        return []
    detail = ", ".join(f"`{v}`:{len(g.get(v, []))}" for v in L_VARIANTS)
    return [f"⚠️ **L 档未跑完：{n}/{L_EXPECTED_ROWS} 个 run**（{detail}）。",
            "下面的数字是**半成品**，不得引用 —— 半成品会给出一个和成品同样"
            "像模像样的排序。", ""]


def table_l_tier() -> str:
    g = _l_rows()
    n_l = max((len(rs) for rs in g.values()), default=0) if g else 0
    L = ["## Table 12 — L tier: does the S-tier ordering survive 8× the compute?", ""]
    if n_l:
        L += [f"`wiki-330m`, 6 tokenizers × {n_l} seeds, 2.0B tokens each, 110.4M total "
              "parameters (85.1M non-embedding, 6.0 tokens/parameter). Same protocol, "
              "same corpus, same probe suite as the S tier — only the scale changes.", ""]
    else:
        L += ["`wiki-330m`, 6 tokenizers, 2.0B tokens each. Same protocol, same corpus, "
              "same probe suite as the S tier — only the scale changes.", ""]
    if not g:
        L += [f"（`research/results/{L_ARMS[0]}.jsonl` 不存在 —— L 档还没开始）", ""]
        return "\n".join(L)
    L += _incomplete_note(g)

    lm = variant_mean(g, "val_bpb")
    sw = _merge(ARMS["wiki-330m"]["main"])
    sm = variant_mean(sw, "val_bpb")
    lg = granularity(g)
    order_l = sorted(lm, key=lambda k: lm[k])
    rank_l = {v: i + 1 for i, v in enumerate(order_l)}

    ns = len(next(iter(sw.values())))
    # ⚠️ n 从数据来，不写死：加固前是 3（只读 `pilot-l.jsonl`），
    #    加固后是 5（`pilot-l` + `pilot-l-s2`）。写死的话，表头会在
    #    换了臂之后继续声称 n=3，而误差棒同时已经变成 5 个种子的 —— 表头
    #    与误差棒说的不是同一件事，读的人没有任何线索。
    L += [f"| L rank | Tokenizer | BPB (L, n={n_l}) | BPB (S, n={ns}) | Δ (L−S) | bytes/token |",
          "|---:|---|---:|---:|---:|---:|"]
    for v in order_l:
        sd = st.stdev([r["val_bpb"] for r in g[v]]) if len(g[v]) > 1 else float("nan")
        ss = (st.stdev([r["val_bpb"] for r in sw[v]]) if v in sw and len(sw[v]) > 1
              else float("nan"))
        d = lm[v] - sm[v] if v in sm else float("nan")
        L.append(f"| {rank_l[v]} | `{v}` | {_f(lm[v])} ± {_f(sd)} | "
                 f"{_f(sm.get(v, float('nan')))} ± {_f(ss)} | {_signed(d)} | "
                 f"{_f(lg.get(v, float('nan')), 2)} |")

    common = [v for v in L_VARIANTS if v in lm and v in sm]
    order_s = sorted(common, key=lambda k: sm[k])
    rho = spearman([lm[v] for v in common], [sm[v] for v in common])
    # 两个规模上的**排序**是否逐字相同。ρ=1 也可能因为**名次交换**以外的原因
    # （并列、非线性）而掩盖细节，所以同时报「完全相同」这个布尔量。
    same = order_s == [v for v in order_l if v in common]
    L += ["", f"Spearman ρ over the {len(common)} shared tokenizers: **{_f(rho, 3)}**; "
              f"identical order: **{'yes' if same else 'no'}**.",
          f"S order: {' > '.join('`' + v + '`' for v in order_s)}.",
          f"L order: {' > '.join('`' + v + '`' for v in order_l if v in common)}.", ""]

    pairs = pairwise_significance(g)
    sep = [p for p in pairs if p["significant"] is True]
    und = [p for p in pairs if not p["decidable"]]
    L += [f"BPB pairwise separability at L: **{len(sep)}/{len(pairs)}** pairs at "
          f"t ≥ 3.0 (±{len(und)} undecidable).", "",
          "| Pair | Δ | t |", "|---|---:|---:|"]
    for p in pairs[:8]:
        L.append(f"| `{p['a']}` vs `{p['b']}` | {_signed(p['delta'])} | "
                 + ("—" if not p["decidable"] else _f(p["t"], 2)) + " |")
    L += ["", f"> ⚠️ The L error bars are **seed-only** (n={n_l}): the window term that the "
          "S-tier Table 10 adds is not available as a separate arm here, because each "
          "L run already averaged 4 window grids internally. L separability is therefore "
          "computed on a **narrower** error bar than S — read it as an upper bound on "
          "resolution, never as a stronger claim.", "",
          "> ⚠️ **The window-corrected counterpart of this count is not available at "
          f"n={n_l}.** `research/results/{EVALWIN_L}` re-evaluates **6 checkpoints (one per "
          "variant, i.e. seed 0)** on 8 independent window grids, and the correction in "
          f"Table 15 combines that window term with the *3-seed* arm — so its "
          "\"3/15 → 2/15\" is a statement about the n=3 arm, not about this table. "
          "Extending it to the full arm means re-running `research.eval_windows` over the "
          "remaining checkpoints and the tokenized corpus, i.e. machine time; until then "
          "the number above has **no** window-corrected version.", "",
          "> The verdict above is also convention-dependent in exactly one direction. "
          "Re-labelling the same 15 pairs on `best_val_bpb` (the minimum over the 10 "
          "evaluation points) gives 1/15 instead of 0/15 — but that σ is smaller by "
          "construction, because a minimum over 10 noisy readings is a *selection*; and "
          "trimming the runs whose gap `末点 − best` exceeds the pre-registered 0.05 BPB "
          "raises the count to 5/15 (7/15 on `best_val_bpb`). Both versions, and the "
          "divergence rate they act on (8 of 30 runs, 26.7%), are reported in "
          "`research/results/pilot-l-two-keys.md`; neither is folded into the numbers here.",
          ""]
    return "\n".join(L)


def table_l_conventions() -> str:
    L = ["## Table 13 — ρ between the BPB ranking and the compositional ranking, at L", "",
         "Same three accounting conventions as Table 5, computed on the L tier.", ""]
    g = _l_rows()
    if not g:
        L += ["（L 档还没有结果）", ""]
        return "\n".join(L)
    L += _incomplete_note(g)
    rows = rho_table(g)
    n0 = len(next(iter(g.values())))
    L += [f"n={n0} per tokenizer", "",
          "| Probe | raw gap | minus density artefact | divided by BPB |",
          "|---|---:|---:|---:|"]
    for r in rows:
        if r.get("missing"):
            continue
        m = r["modes"]
        L.append(f"| {r['label']} | {_signed(m['raw']['all'], 3)} | "
                 f"{_signed(m['adjusted']['all'], 3)} | "
                 f"{_signed(m['normalized']['all'], 3)} |")
    L.append("")
    return "\n".join(L)


#: 基线臂的 S 档结果文件（**自成一套协议**：四个臂，见 pilot-base-s.yaml）。
#: 它不进 `ARMS` —— 那会让它混进主矩阵的均值里，而两者跑的不是同一组分词器。
BASE_ARM = "pilot-base-s"
#: 与主臂共享的两个臂：用来核对「同协议、不同批次」能不能复现。
BASE_SHARED = ("char", "bpe-16000")


def _base_rows() -> dict:
    path = RESULTS / f"{BASE_ARM}.jsonl"
    return load_groups(path) if path.is_file() else {}


def table_baselines() -> str:
    """Table 14 —— 两条现代基线（子字符 / 熵分块）在**等算力协议**下的 S 档结果。

    为什么这张表要独立存在：这两条臂的唯一职责是回答审稿人的「你试过
    Si et al. 2023 与 BLT 那一类做法吗」。它们与主矩阵共用同一套协议
    （10.6M 非嵌入参数 / 164M token / vocab_pad 32000 / 3 seeds），所以数字
    可以直接与 Table 3 的 S 档对照；但**不能并进主矩阵的均值** —— 分子不同
    （4 个臂 vs 6 个臂），合并会让两边的 mean 都换一个意思。

    ⚠️ 这张表**故意不输出 ρ 判决**：只有 4 个臂，ρ 是在 4 个点上算的，去掉任一点
    就跳 0.4。`research.aggregate --pilot` 会照常打一行判决，那是给主 S 档（6 臂）
    写的；用在这个文件上会得出「核心主张不成立」这种由 n=4 造出来的结论。
    判决的正确来源是 Table 5/13 与 `pilot-l-analysis.md`。
    """
    L = ["## Table 14 — Modern baselines under the equal-compute protocol "
         "(S tier, wiki-330m)", "",
         "Same protocol as Tables 2/3 (10.6M non-embedding parameters, 164M tokens, "
         "`vocab_pad` 32,000, 3 seeds); only the tokenizer set differs. "
         "`entropybpe-16000` shares `bpe-16000`'s vocabulary budget on purpose, so the "
         "only difference between those two rows is **whether the boundaries are chosen "
         "by entropy**.", ""]
    g = _base_rows()
    if not g:
        L += ["（`research/results/pilot-base-s.jsonl` 不存在 —— 基线臂还没跑）", ""]
        return "\n".join(L)

    m = variant_mean(g, "val_bpb")
    gran = granularity(g)
    sw = _merge(ARMS["wiki-330m"]["main"])
    sm = variant_mean(sw, "val_bpb")

    L += ["| Tokenizer | vocab (real / model) | B/token (probe) | B/token (corpus) | "
          "BPB (S, n=3) | train BPB | BPB if in the main arm |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for v in sorted(m, key=lambda k: m[k]):
        rs = g[v]
        sd = st.stdev([r["val_bpb"] for r in rs]) if len(rs) > 1 else float("nan")
        tr = st.fmean([r.get("train_bpb", float("nan")) for r in rs])
        tk = rs[0].get("tokenizer") or {}
        corpus_bpt = (tk.get("train_bytes") or 0) / max(1, tk.get("train_tokens") or 1)
        vocab = f"{tk.get('vocab_size'):,} / {tk.get('model_vocab_size'):,}"
        # ⚠️ 不在主臂里的两个新臂**不能写裸破折号**：破折号在本项目的
        #    `test_no_table_silently_degrades_to_dashes` 里是「上游返回了 nan」的
        #    指纹，而这里是「这个量对该行不存在」。写清楚，别让读者去猜。
        ref = _f(sm[v]) if v in sm else "not in the main arm"
        L.append(f"| `{v}` | {vocab} | {_f(gran.get(v, float('nan')), 2)} | "
                 f"{_f(corpus_bpt, 3)} | {_f(m[v])} ± {_f(sd)} | {_f(tr)} | {ref} |")

    L += ["", "Two readings the table alone does not give:", ""]
    for v in BASE_SHARED:
        if v in m and v in sm:
            L.append(f"- `{v}`: **{_f(m[v])}** here vs **{_f(sm[v])}** in the main S arm "
                     f"(Δ = {_signed(m[v] - sm[v])}) — a different batch of runs under the "
                     f"same protocol. That agreement is the evidence that the whole chain "
                     f"(tokenize → cache → load → equal-compute training → probe eval) "
                     f"reproduces.")
    L += ["",
          "> ⚠️ `vocab` is **real / model-side**. Every arm is padded to 32,000 on the "
          "model side, so the model-side number is the experimental condition and the "
          "real number is the descriptive one (it sets how much text a fixed token "
          "budget covers). Reporting only one of them makes `subchar` look like it has "
          "twice `char`'s vocabulary.",
          ">",
          "> ⚠️ `subchar` pays a **disclosed** price: at ~1.05 B/token it sees about "
          "1/2.4 of the text `char` sees under the same token budget — the same kind of "
          "trade as `byte`'s 1 token/byte, not a defect.",
          ">",
          "> ⚠️ The `--pilot` verdict that `research.aggregate` prints on this file is "
          "**not a verdict**: ρ there is computed over 4 tokenizers.", ""]
    return "\n".join(L)


#: 跨域 fertility 的产物（`measure_fertility.py` 写出后拷进仓库）。
FERTILITY_JSON = "fertility-crossdomain.json"
#: 后训练面板的四档对照（`python -m research.posttrain_mc table` 写出）。
POSTTRAIN_MC_JSON = "posttrain-mc.json"
#: 笔记知识探针的产物（`python -m research.notes_probe build` 写出）。
NOTES_PROBE_JSON = "notes-probe.json"


def _absent(NAME: str, how: str) -> list[str]:
    """产物不存在时给出的说明 —— 空表会被当成「算出来是 0」，所以必须说话。"""
    return [f"（`research/results/{NAME}` 不存在。{how}）", ""]


def _fertility_col(toks: dict, name: str, col: str) -> dict:
    return (toks.get(name) or {}).get(col) or {}


def _bpt(toks: dict, name: str, col: str) -> float:
    return float(_fertility_col(toks, name, col).get("bytes_per_token", float("nan")))


def table_cross_domain_fertility() -> str:
    """Table 16 —— 同一批分词器在三份文本上的粒度（B/token）。

    ⚠️ 这张表的主要用途是记一个**负结果**：名次跨域**没有**变。
    早先的预期是「换个域名次就翻脸」，实测没兑现，所以论文里不许那么写。
    真正跨域变的是**间距**（粗化倍数与阶梯收益），见本表下方两段。

    ⚠️ `code_raw` 那一列是**未经规范化的原始代码块**，而 `normalize()` 当时
    正在吃行首缩进（4 空格压成 1 个）。所以该列上唯一那处名次翻转
    （`entropybpe-16000` vs `bpe-4000`）**很可能是规范化器的产物**，
    缩进修复后**必须重测**才能确认。表里明确标了「pending re-test」。
    """
    p = RESULTS / FERTILITY_JSON
    L = ["## Table 16 — Cross-domain granularity: the ranking holds, the spacings do not", "",
         "`measure_fertility.py`: the *same* tokenizer artifacts re-encoded over three text "
         "columns. Bytes per token; larger = coarser. The pipeline columns are the built "
         "corpora; the `_raw` columns are the un-normalised uploads.", ""]
    if not p.is_file():
        return "\n".join(L + _absent(
            FERTILITY_JSON, "在 GPU 机上跑 `measure_fertility.py --out <json>` 后拷回来"))
    d = json.loads(p.read_text(encoding="utf-8"))
    toks, ranks = d["tokenizers"], d["ranks"]
    cols = [c for c in ("wiki", "notes", "code", "notes_raw", "code_raw")
            if any(_bpt(toks, n, c) == _bpt(toks, n, c) for n in toks)]
    names = sorted(toks, key=lambda n: -_bpt(toks, n, "wiki"))
    L += ["| Tokenizer (vocab) | " + " | ".join(cols) + " |",
          "|---" + "|---:" * len(cols) + "|"]
    for n in names:
        label = n.replace("-pad32000", "")
        cells = []
        for c in cols:
            v = _bpt(toks, n, c)
            cells.append(f"{v:.4f}" if v == v else "✗")
        L.append(f"| `{label}` ({toks[n]['vocab_size']:,}) | " + " | ".join(cells) + " |")
    if "subchar-pad32000" in toks:
        dw = {c: _bpt(toks, "subchar-pad32000", f"{c}_docwise")
              for c in ("notes", "code")}
        L += ["", "`subchar`'s vocabulary is a **closed character set**, so it cannot encode "
              "text it has not seen: the `notes` and `code` columns raise "
              "`KeyError: 字符 '∣' 不在词表里` (8 distinct characters / 146 occurrences). "
              "Its proxy column, skipping OOV documents one by one, gives "
              + " / ".join(f"{c} **{v:.4f}**" for c, v in dw.items() if v == v)
              + " — i.e. ≈ `char`, because on ASCII-heavy code its \"fineness\" "
                "disappears. `char` degrades the same text silently (146 `<unk>`, "
                "0.06% of bytes)."]
    L += ["", "**Adjacent-rank spacings (relative), per column:**", "",
          "| Pair | " + " | ".join(cols) + " |",
          "|---" + "|---:" * len(cols) + "|"]
    for a, b in ((names[i], names[i + 1]) for i in range(len(names) - 1)):
        if "subchar-pad32000" in (a, b):
            continue
        cells = []
        for c in cols:
            va, vb = _bpt(toks, a, c), _bpt(toks, b, c)
            cells.append(f"{100 * (va - vb) / vb:.1f}%" if va == va and vb == vb else "✗")
        L.append(f"| `{a.replace('-pad32000', '')}` > `{b.replace('-pad32000', '')}` | "
                 + " | ".join(cells) + " |")
    L += ["", "**The quantities that actually move across domains:**", "",
          "| Quantity | " + " | ".join(cols) + " |",
          "|---" + "|---:" * len(cols) + "|"]
    for label, fn in (("BPE (`bpe-32000`) ÷ `char`", None), ("`bpe-4000` → `bpe-32000` gain", None)):
        cells = []
        for c in cols:
            hi, mid = _bpt(toks, "bpe-32000-pad32000", c), _bpt(toks, "bpe-4000-pad32000", c)
            base = _bpt(toks, "char-pad32000", c)
            val = (hi / base if label.startswith("BPE") else 100 * (hi - mid) / mid)
            cells.append(f"{val:.3f}" if label.startswith("BPE") else f"{val:.1f}%")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    order = " > ".join(f"`{n.replace('-pad32000', '')}`" for n in names)
    L += ["", f"Ranking by bytes/token: {order}.", "",
          "Rank identity between columns, counting only the tokenizers both columns have:", ""]
    for c in cols[1:]:
        a, b = set(ranks.get("wiki", [])), set(ranks.get(c, []))
        shared = a & b
        same = [n for n in ranks["wiki"] if n in shared] == [n for n in ranks[c] if n in shared]
        L.append(f"- `wiki` vs `{c}`: {len(shared)} shared → **{'identical' if same else '★ DIFFERENT'}**"
                 + ("" if same else " ⚠️"))
    L += ["", "> ⚠️ **The expected reversal did not happen.** The ranking is identical on "
          "every comparable column, so \"the ordering flips when you change the domain\" "
          "must **not** be written into the paper. What changes is the spacing.",
          ">",
          "> ⚠️ **Pending re-test.** The one exception is the *un-normalised* `code_raw` "
          "column, where `entropybpe-16000` and `bpe-4000` swap. That column is exactly the "
          "one `normalize()` was eating indentation from, so the swap is most likely an "
          "artifact of the normaliser rather than a property of the code domain. Re-measure "
          "it with the fixed `normalize()` before treating it as a finding.", ""]
    return "\n".join(L)


#: K-12 混排域的跨域 fertility（`measure_fertility.py` 写出，与 Table 16 同一份脚本）。
FERTILITY_K12_JSON = "fertility-k12.json"
#: 混排域独有的两个量：数学符号切分、normalize 版本差（`research/k12_mixed_domain.py`）。
K12_MIXED_JSON = "k12-mixed-domain.json"
K12_SHORT = "-pad32000"


def _k12_mixed() -> dict | None:
    """读混排域那两个量的产物；不存在时返回 ``None``，由调用方写清缺什么。"""
    p = RESULTS / K12_MIXED_JSON
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _k12_bpt(toks: dict, name: str, col: str) -> float:
    return float((toks.get(name) or {}).get(col, {}).get("bytes_per_token", float("nan")))


def _k12_norm_block(mixed: dict | None) -> list[str]:
    """normalize 版本限定那一块 —— 它是 Table 20 的**成立条件**，不是脚注。

    ⚠️ 两版 normalize 的输出差必须**同时**给 token 数与 B/token：旧版把行首缩进压成
    1 个空格，字节与 token 一起减少（实测 code 域 byte 少 19.8%），只看 token 数会把
    「文本变短了」读成「分词器变细了」，两个方向的结论正好相反。
    """
    if not mixed:
        return []
    nv = mixed["normalize_versions"]
    if not nv.get("available"):
        return ["", "> ⚠️ 旧版 `normalize()` 取不到（" + str(nv.get("error"))
                + "），版本差**未量** —— 三列的语料不是同一版建的，此时该表不成立。"]
    L = ["", "**Is the column an artefact of the normaliser?** The three corpora were "
         "not built by the same `normalize()`. Pre-fix version taken live from "
         f"`git show {nv['rev']}:data/pipeline.py` (source sha1 `{nv['source_sha1']}`), "
         "so this is a measurement, not a recollection:", "",
         "| Source text | lines | lines the versions disagree on | token-count change "
         "(min → max over tokenizers) | B/token change |", "|---|---:|---:|---|---:|"]
    for label, rec in nv["per_source"].items():
        deltas, bpt = [], []
        for cell in rec.values():
            if not isinstance(cell, dict):
                continue
            a, b = cell.get("pre_fix"), cell.get("fixed")
            if isinstance(a, int) and isinstance(b, int) and b:
                deltas.append(100 * (a / b - 1))
            v = cell.get("pre_fix_vs_fixed_pct")
            if isinstance(v, float):
                bpt.append(v)
        if deltas:
            L.append(f"| `{label}` | {rec['lines']:,} | {rec['lines_differing']:,} | "
                     f"{min(deltas):+.3f}% → {max(deltas):+.3f}% | "
                     f"{min(bpt):+.3f}% → {max(bpt):+.3f}% |")
    L += ["", "> ⚠️ **Reading.** `+0.000%` with `0` disagreeing lines means the version "
          "difference cannot move that column at all — K-12 textbooks carry no indentation "
          "runs, so the `k12` column is version-independent. Two caveats on the other "
          "columns: `wiki` is frozen pre-fix and cannot be recomputed (its stored text is "
          "a fixed point of **both** normalisers — the fix commit measured pure prose at "
          "+0.00%, so nothing is expected to move); the `code` column above was **rebuilt "
          "locally with the fixed normaliser**, because the machine that built the "
          "Table 16 corpora is offline — had it been built pre-fix, as Table 16's was, its "
          "B/token would differ by up to +12.8%. The `code_raw` row is the size of that "
          "confound."]
    return L


def table_k12_fertility() -> str:
    """Table 20 —— K-12 混排域：名次第三次没变，间距被压到刀刃。

    ⚠️ 这一列**不能**当成「域的效应」直接读：三列的语料不是同一版 `normalize()` 建的
    （wiki / code 建在 `b88e9b0` 之前，k12-mix 建在之后）。差别有多大由
    :func:`_k12_norm_block` 现算，它是本表的限定条件。

    ⚠️ `subchar` 在 code 与 k12 两列上**整片失败**（封闭词表抛 `KeyError`），
    所以它在 wiki 上的 1.05 B/token 不是它能带进混排域的粒度。
    """
    p = RESULTS / FERTILITY_K12_JSON
    L = ["## Table 20 — K-12: the ranking survives a third domain, the spacing thins out",
         "", "`measure_fertility.py`, same columns and same tokenizer artifacts as Table 16, "
         "with `corpus/k12-mix` added as a third domain. Bytes per token; larger = coarser.",
         ""]
    if not p.is_file():
        return "\n".join(L + _absent(FERTILITY_K12_JSON,
                                     "跑 measure_fertility.py --out <json>"))
    d = json.loads(p.read_text(encoding="utf-8"))
    toks, ranks = d["tokenizers"], d["ranks"]
    cols = [c for c in ("wiki", "code", "k12", "code_raw")
            if any(_k12_bpt(toks, n, c) == _k12_bpt(toks, n, c) for n in toks)]
    names = sorted(toks, key=lambda n: -_k12_bpt(toks, n, "wiki"))
    L += ["| Tokenizer (vocab) | " + " | ".join(cols) + " |",
          "|---" + "|---:" * len(cols) + "|"]
    for n in names:
        cells = [f"{_k12_bpt(toks, n, c):.4f}" if _k12_bpt(toks, n, c) == _k12_bpt(toks, n, c)
                 else "✗" for c in cols]
        L.append(f"| `{n.replace(K12_SHORT, '')}` ({toks[n]['vocab_size']:,}) | "
                 + " | ".join(cells) + " |")
    L += ["", "**Adjacent-rank spacings, per column.** A pair whose gap collapses is a pair "
          "the domain could flip:", "",
          "| Pair | " + " | ".join(cols) + " |", "|---" + "|---:" * len(cols) + "|"]
    for i in range(len(names) - 1):
        a, b = names[i], names[i + 1]
        if "subchar" in (a, b):
            continue
        va, vb = _k12_bpt(toks, a, "wiki"), _k12_bpt(toks, b, "wiki")
        cells = []
        for c in cols:
            x, y = _k12_bpt(toks, a, c), _k12_bpt(toks, b, c)
            cells.append(f"{100 * (x - y) / y:.1f}%" if x == x and y == y else "✗")
        L.append(f"| `{a.replace(K12_SHORT, '')}` > `{b.replace(K12_SHORT, '')}` | "
                 + " | ".join(cells) + " |")
    L += ["", "Rank identity against `wiki`, counting only tokenizers both columns have:", ""]
    for c in cols[1:]:
        shared = set(ranks.get("wiki", [])) & set(ranks.get(c, []))
        seq_w = [n for n in ranks.get("wiki", []) if n in shared]
        seq_o = [n for n in ranks.get(c, []) if n in shared]
        L.append(f"- `wiki` vs `{c}`: {len(seq_w)} shared → "
                 f"**{'identical' if seq_w == seq_o else '★ DIFFERENT'}**")
    mixed = _k12_mixed()
    if mixed:
        ms = mixed["math_symbols"]
        own = ms["n_single_token_by_tokenizer"]
        L += ["", "`subchar`'s vocabulary is a closed character set, so on both non-wiki "
              "columns it **cannot encode the corpus at all** (`KeyError`); its 1.05 B/token "
              "on wiki is not a granularity it can carry into a mixed domain. It also owns "
              f"only {own.get('subchar-pad32000')} of {ms['n_chars']} probed characters as a "
              f"single token, versus {own.get('char-pad32000')} for `char` and "
              f"{own.get('bpe-32000-pad32000')} for `bpe-32000`."]
    L += _k12_norm_block(mixed)
    return "\n".join(L)


def table_k12_math_symbols() -> str:
    """Table 21 —— 混排域独有的角度：阿拉伯数字与数学符号各被切成几个 token。

    ⚠️ 单字符列与语料规模无关（只与词表有关），所以「`+` 是 1 个 token」这类结论
    可以外推到任意 K-12 文本；而 `in sample` 那一列是 20 万字符的样本口径，
    某个符号在那里计数为 0 **不代表**它在语料里不存在 —— 实测全语料 `÷` 1,695 次、
    `π` 411 次、`∫` 与 `²` 0 次。
    """
    L = ["## Table 21 — Digits and maths symbols in the mixed domain", ""]
    mixed = _k12_mixed()
    if not mixed:
        return "\n".join(L + _absent(K12_MIXED_JSON,
                                     "跑 python -m research.k12_mixed_domain"))
    names = sorted(mixed["tokenizers"])
    ms = mixed["math_symbols"]
    rows = {r["ch"]: r for r in ms["probe_chars"]}
    L += [f"{mixed['sample_chars']:,} characters of `{mixed['corpus']}`. Each cell is the "
          "number of tokens that tokenizer needs for the **single character**; a bold `1` "
          "means the tokenizer owns that symbol outright.", "",
          "| Char | in sample | " + " | ".join(f"`{n.replace(K12_SHORT, '')}`" for n in names)
          + " |", "|---|---:|" + "---:|" * len(names)]
    sel = [c for c in "+-×÷=∫π" if c in rows] + \
          [c for c in ("0", "9", "²", "≤", "√", "α", "（", "。", "x")
           if c in rows and c not in "+-×÷=∫π"]
    for ch in sel:
        r = rows[ch]
        cells = []
        for n in names:
            t = r["tokens"].get(n)
            cells.append(f"**{t}**" if t == 1 else ("✗" if t is None else str(t)))
        L.append(f"| `{ch}` | {r['count_in_sample']:,} | " + " | ".join(cells) + " |")
    L += ["", "| Tokenizer | probed characters owned as a single token (of "
          f"{ms['n_chars']}) |", "|---|---:|"]
    for n in names:
        L.append(f"| `{n.replace(K12_SHORT, '')}` | "
                 f"{ms['n_single_token_by_tokenizer'][n]} |")
    L += ["", "**Numbers.** Below: fixed literals, then the corpus's own "
          f"{mixed['numbers']['digit_runs_measured']:,} digit runs.", "",
          "| Literal | " + " | ".join(f"`{n.replace(K12_SHORT, '')}`" for n in names) + " |",
          "|---|" + "---:|" * len(names)]
    for lit, per in mixed["numbers"]["literals"].items():
        L.append(f"| `{lit}` | " + " | ".join(str(per[n]) for n in names) + " |")
    L += ["", "| Tokenizer | tokens per digit (mean) | min | max |", "|---|---:|---:|---:|"]
    for n in names:
        pd = mixed["numbers"]["per_digit"][n]
        L.append(f"| `{n.replace(K12_SHORT, '')}` | {pd['tokens_per_digit_mean']:.4f} | "
                 f"{pd['tokens_per_digit_min']:.4f} | {pd['tokens_per_digit_max']:.4f} |")
    L += ["", "**Expressions.** Whole formulas, not single characters — this is where the "
          "granularity ranking of Table 20 does *not* carry over (a character-level "
          "vocabulary cannot merge digits, so `char` loses ground on long literals while "
          "winning on rare symbols):", "",
          "| Expression | " + " | ".join(f"`{n.replace(K12_SHORT, '')}`" for n in names) + " |",
          "|---|" + "---:|" * len(names)]
    for row in mixed["expressions"]["probe_exprs"]:
        L.append(f"| `{row['expr']}` | "
                 + " | ".join(str(row["tokens"].get(n, "✗")) for n in names) + " |")
    return "\n".join(L)


def table_posttrain_panel() -> str:
    """Table 17 —— 后训练四档面板（修 `mc_accuracy` 前后）+ 题面污染检查。

    ⚠️ `dpo` 的 `mc_acc` = 0.92 是**被污染**的：造偏好对的配方与造干扰项的配方
    是同一套，所以那部分在量它被训练过的目标本身。`base` / `cpt` / `sft` 是干净
    对照，三者两两都不显著（p 全 > 0.26）—— **「CPT 买到知识」仍然没有证据。**
    """
    p = RESULTS / POSTTRAIN_MC_JSON
    L = ["## Table 17 — The post-training panel, and why `mc_acc` on DPO is not evidence", "",
         "`python -m research.posttrain_mc table`. Four stages, **evaluation only — no "
         "retraining**. `old` is the pre-fix metric set (no length normalisation); `new` "
         "adds `mc_acc` / `mc_rank` / `mc_mrr` on the same 100 held-out items.", ""]
    if not p.is_file():
        return "\n".join(L + _absent(
            POSTTRAIN_MC_JSON, "跑 `python -m research.posttrain_mc table --old-dir ... "
                               "--new-dir ... --probe-json ...` 生成"))
    d = json.loads(p.read_text(encoding="utf-8"))
    stages = d["stages"]
    keys = [k for k in ("format_instruct", "cloze_exact_instruct", "repeated_instruct",
                        "repeated_raw", "val_bpb", "mc_acc", "mc_rank", "mc_mrr")
            if all(k in d["new"][s] for s in stages)]
    L += ["| Stage | " + " | ".join(f"`{k}`" for k in keys) + " |",
          "|---" + "|---:" * len(keys) + "|"]
    for s in stages:
        cells = [f"{d['new'][s][k]:.4f}" if isinstance(d["new"][s][k], float)
                 else str(d["new"][s][k]) for k in keys]
        L.append(f"| `{s}` | " + " | ".join(cells) + " |")
    drift = d["legacy_drift"]
    L += ["", f"The pre-fix metrics are **bit-identical** between the two panels "
          f"(max |Δ| = {drift['max_abs_diff']:.1e}, comparable = {drift['comparable']}). "
          f"`val_bpb` for `base` is `{d['new']['base']['val_bpb']!r}` in both, and since "
          f"`val_bpb` is computed straight from the validation token stream, that proves "
          f"**both panels read an identical token stream** — consistent with the claim that "
          f"the corpus pipeline change did not perturb evaluation, though the direct "
          f"evidence for \"prose is unaffected\" is the byte-level +0.00% measurement."]
    sig = d.get("significance") or {}
    if sig.get("pairs"):
        L += ["", "| Pair | Δacc | p | significant at 0.05 |", "|---|---:|---:|:---:|"]
        for k, v in sig["pairs"].items():
            ok = abs(v["p"]) < sig["alpha"]
            L.append(f"| {k} | {100 * v['delta']:+.0f}pt | {v['p']:.4f} | "
                     f"{'**yes**' if ok else 'no'} |")
    cont = d.get("contamination") or {}
    if cont.get("result"):
        L += ["", "Contamination scan — the probe text searched for **verbatim** in every "
              "training stream (a measurement, not a declaration):", "",
              "| Stream | 60-char needle | 24-char needle |", "|---|---:|---:|"]
        for name, r in cont["result"].items():
            L.append(f"| {name} | {r['long_hits']}/{r['n']} | {r['short_hits']}/{r['n']} |")
        st = cont.get("clean_recheck_strict") or {}
        if st:
            L += ["", f"Dropping the {st['n_leaked']} strict-match items leaves "
                      f"{st['n_keep']}; the ordering does not change "
                      f"({' > '.join('`' + s + '`' for s in st['order_clean'])})."]
    L += ["", "> ⚠️ **`dpo`'s `mc_acc` is contaminated.** `to_dpo()` builds preference pairs "
          "as `chosen = the true answer / rejected = another sample's true answer / similar "
          "length, tolerance 3`, and `to_multiple_choice()` builds distractors with **the "
          "same recipe** (tolerance 4×n pool). So part of DPO's `mc_acc` measures the "
          "objective it was trained on, not independent knowledge.",
          ">",
          "> ⚠️ **Therefore \"CPT buys knowledge\" still has no supporting evidence.** "
          "base / CPT / SFT were never trained on that recipe and are the clean control; "
          "pairwise paired McNemar between them is significant **nowhere**. Do not report "
          "a CPT gain.",
          ">",
          "> ⚠️ `cloze_exact` is **0.00 on all four stages** — a floor effect from a metric "
          "that is too strict, not four models scoring zero.", ""]
    return "\n".join(L)


def table_notes_probe() -> str:
    """Table 18 —— 笔记知识探针的构造统计（一把**尚未在模型上验证**的尺子）。

    ⚠️ 它的关键性质只有一条：**题面从未进过任何训练语料**（建模的动机就是
    Table 17 里那次污染）。但**它还没跑过四档模型**，所以「有分辨力」目前
    只有构造层面的论证 —— 玩具模型上 `cloze_mc` 0.375 vs 随机 0.25 只证明管道可用。
    """
    p = RESULTS / NOTES_PROBE_JSON
    L = ["## Table 18 — The notes probe: a second ruler, built and audited but not yet validated", "",
         "`python -m research.notes_probe build`. Built from the author's own study notes, "
         "with the one property that matters: **no probe text has ever entered any training "
         "corpus.** The gold answers for code items come from **actually executing** the "
         "code, not from copying the comment beside it.", ""]
    if not p.is_file():
        return "\n".join(L + _absent(
            NOTES_PROBE_JSON, "在含 `notes-corpus` 的机器上跑 "
                              "`python -m research.notes_probe build` 生成"))
    d = json.loads(p.read_text(encoding="utf-8"))
    g = d["stats"]["groups"]
    L += ["| Family | Items | Mean prompt (chars) | Mean answer (chars) | Source notes | Verified |",
          "|---|---:|---:|---:|---:|---:|"]
    for k in sorted(g):
        b = g[k]
        L.append(f"| `{k}` | {b['n']} | {b['prompt_mean']} | {b['answer_mean']} | "
                 f"{b['notes']} | {b['verified']}/{b['n']} |")
    total = d["stats"]["total"]
    code = sum(g[k]["n"] for k in g if k.startswith("code"))
    mc = d["stats"].get("mc") or {}
    mc_n = sum(b["n"] for b in mc.values())
    audit = d.get("audit") or {}
    n_bad = sum(len(v) for k, v in audit.items() if k != "n")
    tiers = d["stats"].get("tiers") or {}
    L += ["", f"**{total}** raw items and **{mc_n}** finished multiple-choice items. "
          f"Code items are **{code} of {total} = {100 * code / total:.1f}%** — this project's "
          f"corpora previously contained **0%** code. `audit_items` reports **{n_bad} "
          f"violations** across {audit.get('n', total)} items."]
    if mc.get("cloze"):
        L.append(f"Equal-length distractors: **{100 * mc['cloze']['len_gap']['equal_share']:.1f}%** "
                 f"of the finished cloze multiple-choice items are exactly equal length.")
    if tiers:
        L.append("Fill-in tiers: " + ", ".join(f"tier {k} = {v}" for k, v in sorted(tiers.items()))
                 + " (tier 0 carries a delimiter or cue word; tier 1 is closed-form only).")
    L += ["", "> ⚠️ **It has never been run through the four stages**, so \"it has "
          "resolution\" is a construction-level argument only. On a toy model (1.05M "
          "parameters, byte vocabulary, `block_size` 128, CPU) the first 40 `cloze_mc` items "
          "score `mc_acc` 0.375 against a 0.25 chance rate and the first 25 `code_expr_mc` "
          "items 0.240. **That demonstrates the plumbing works; it is not evidence of "
          "resolution.**",
          ">",
          "> ⚠️ Six further weaknesses travel with this table, and none of them is minor: "
          "(1) generative fill-in may still be on the floor — \"tier 1 = 136/200\" means the "
          "continuation is constrained, not that a 110M model emits it verbatim; "
          "(2) quoted-string answers (62 items) are not strictly unique, so verbatim scoring "
          "would mark a paraphrase wrong (the MC form is unaffected); "
          "(3) every `code_run`/`code_expr` item comes from the *same* Python note — of 523 "
          "code blocks only ~23–43 can run locally, produce a deterministic output and not "
          "carry the answer in the source; "
          "(4) `code_fill`'s load-bearing verification covers only **5/113 = 4.4%**, so "
          "\"is this line uniquely inferable?\" has no mechanical evidence for the rest; "
          "(5) the plan hoped the probe would catch the note being wrong — it did not "
          "(32/32 note claims agree with execution), so \"gold must come from execution\" "
          "cannot be quoted as a validated necessity on this corpus; "
          "(6) code prompts are hundreds of characters long, so feeding them straight to the "
          "unmodified `PT.mc_accuracy` raises `AssertionError: input exceeds block_size` "
          "(reproduced at `block_size=128`) — use `NP.score_mc_items`, which left-truncates "
          "internally.", ""]
    return "\n".join(L)


GEN_JSON = "pilot-l-generation.json"


def table_l_generation() -> str:
    """Table 19 —— 生成侧面板：BPB 与生成质量在这些变体上**不共线**。

    ⚠️ 编号是 19 不是 17：`Table 17` 是后训练面板、`Table 18` 是 notes 探针，
    都在本模块里先占了号。⚠️ 这里**不再**靠「放在函数末尾」换单调 ——
    本函数后面还有 20 / 21 两张（K-12 混排域），单调由 `TABLE_RENDERERS` 统一保证。

    ⚠️ 这张表的每一格都来自 `research/generation_panel.py` 的产物，正文不许手抄。
    它同时是一个**防假象**的载体：长度敏感的量都成对给出（原始口径 vs 等字节口径
    ``@b{N}``），并且报出每个轴与 ``n_chars`` 的秩相关 —— 「指标涨了其实只是变长了」
    这一条必须在表里就能被推翻，而不是靠正文的保证。

    产物依赖 6 个 L 档 checkpoint（seed 0）、分词产物与 val 分片，所以它是
    gitignore 的；缺文件时给出怎么把它生成出来，而不是一张空表。
    """
    p = RESULTS / GEN_JSON
    L = ["## Table 19 — Generation quality is a second axis, and it is not collinear with BPB",
         ""]
    if not p.is_file():
        return "\n".join(L + _absent(
            GEN_JSON,
            "在**本地 CPU** 上跑 `python -m research.generation_panel prompts` 然后 "
            "`python -m research.generation_panel run --workers 12 --threads 1`，"
            "最后 `python -m research.generation_panel report`"))
    d = json.loads(p.read_text(encoding="utf-8"))
    # 局部导入：轴的定义只有一份（`generation_panel.RANK_AXES`），但为一张表在模块层
    # 拉起 torch 不划算 —— 它让 `summary_tables` 的启动慢一个数量级。
    from research.generation_panel import RANK_AXES
    pr = d["protocol"]
    modes = d["modes"]
    variants = d["variants"]
    L += [f"{d['n_samples']['val']} generations on validation-set fragments "
          f"({d['n_prompts_per_variant'][variants[0]]} prompts × {len(variants)} variants × "
          f"{len(modes)} decoding modes), {pr['n_tokens']} tokens each, "
          f"temperature {pr['temperature']}, top-k {pr['top_k']}, top-p {pr['top_p']}, "
          f"repeat penalty {pr['repeat_penalty']}, seed {pr['seed']}. "
          f"Machine: {d['machine']['device']}, torch {d['machine']['torch']}, "
          f"{d['machine']['workers']} workers × {d['machine']['threads']} threads on "
          f"{d['machine']['cores']} logical cores. "
          f"Equal-byte control: every length-sensitive quantity is recomputed after "
          f"truncating each output to {pr['eq_bytes']} B (`@b{pr['eq_bytes']}`).", ""]

    for mode in modes:
        L += [f"**Mode `{mode}`**", "",
              "| Axis (better) | " + " | ".join(f"`{v}`" for v in variants) + " |",
              "|---|" + "---:|" * len(variants)]
        for k, lb, label in RANK_AXES:
            row = d["moments"][mode][k]
            cells = []
            for v in variants:
                mu, sd = row[v]["mean"], row[v]["sd"]
                cells.append(f"{_f(mu, 3)} ± {_f(sd, 3)}" if mu == mu else "—")
            L.append(f"| {label} ({'low' if lb else 'high'}) | " + " | ".join(cells) + " |")
        L.append("")

    tags = list(d["rank_vs_bpb"][modes[0]][RANK_AXES[0][0]])
    n_arm = max((d.get("bpb", {}).get("n_seeds") or {"x": 0}).values())
    L += ["**Rank correlation against BPB (ρ / flipped pairs out of 15).** "
          "All four BPB conventions are shown because they disagree with each other: "
          f"endpoint vs `best_val_bpb`, and {n_arm}-seed mean vs seed 0.", "",
          "| Mode | Axis | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
    for mode in modes:
        for k, _, label in RANK_AXES:
            cells = []
            for t in tags:
                r = d["rank_vs_bpb"][mode][k][t]
                cells.append(f"{_f(r['rho'], 2)} / {r['n_pair_flips']}")
            L.append(f"| `{mode}` | {label} | " + " | ".join(cells) + " |")
    L += [""]
    for t in tags:
        kk, which = t.split("·")
        # ⚠️ 标签里的 n 是生成器现拼的（`<口径>·<n>seed`），这里只按「是不是 seed0」分流
        field = "mean_seed0" if which == "seed0" else "mean_all_seeds"
        order = sorted(variants, key=lambda v: d["bpb"]["keys"][kk][field][v])
        L.append(f"- BPB `{t}` (best → worst): " + " > ".join(f"`{v}`" for v in order))
    L += [""]

    L += ["**Separability.** Criterion reused from "
          "`research.pilot_analysis.pairwise_significance`: three-state, `|t| ≥ 3.0`. "
          "Multiplicity correction as in `notes_probe_eval`: Bonferroni α = 0.05 / 15.", "",
          "| Mode | Axis | separated (\\|t\\|≥3.0) | separated (Bonferroni) | undecidable | degenerate |",
          "|---|---|---:|---:|---:|---:|"]
    for mode in modes:
        for k, _, label in RANK_AXES:
            r = d["pairs"][mode][k]
            L.append(f"| `{mode}` | {label} | **{r['n_sep_t3']}/{r['n_pairs']}** | "
                     f"{r['n_sep_bonferroni']}/{r['n_pairs']} | {r['n_undecidable']} | "
                     f"{r['n_degenerate']} |")
    L += ["", "> Degenerate = both groups are the same constant (`se = 0`, `Δ = 0`). "
          "`welch` returns `t = inf` there, which `|t| ≥ 3.0` would read as *separated*: "
          "zero information scored as a significant difference. Those pairs are downgraded "
          "to undecidable here and counted in their own column.", ""]

    L += ["**Length artefact check.** `ρ(axis, n_chars)` near ±1 means the axis is mostly "
          "length. The equal-byte column re-ranks the same variants after truncating every "
          "output to the same byte budget, i.e. after taking away the free extra material "
          "that coarse tokenizers get at a fixed *token* budget.", "",
          "| Mode | Axis | ρ(axis, chars) | equal-byte re-rank flips | raw order | equal-byte order |",
          "|---|---|---:|---:|---|---|"]
    for mode in modes:
        for k, _, label in RANK_AXES:
            a = d["artifact"][mode][k]
            eb = a["equal_bytes"]
            L.append(f"| `{mode}` | {label} | {_signed(a['rho_with_n_chars'], 2)} | " +
                     (f"{eb['n_pair_flips']}/15" if eb else "—") + " | " +
                     (" > ".join(eb["order_raw"]) if eb else "—") + " | " +
                     (" > ".join(eb["order_eq"]) if eb else "—") + " |")
    L += [""]

    L += ["**Can the generation side split the pairs BPB calls tied?**", "",
          "| Mode | Axis | of BPB-endpoint tied pairs: separated (Welch) | separated (per-prompt paired) |",
          "|---|---|---:|---:|"]
    for mode in modes:
        for k, _, label in RANK_AXES:
            row = d["addressed"][mode][k]
            if "val_bpb" not in row:
                continue
            r = row["val_bpb"]
            L.append(f"| `{mode}` | {label} | {r['n_sep_welch']}/{r['n_tied']} | "
                     f"{r['n_sep_paired']}/{r['n_tied']} |")
    L += ["", "**Diversity across prompts** (pooled; descriptive only, no test):", "",
          "| Variant | Mode | pooled 3-gram repeat rate | unique outputs | modal first-16 share |",
          "|---|---|---:|---:|---:|"]
    for key in sorted(d["diversity_pooled"]):
        v, mode = key.split("|")
        x = d["diversity_pooled"][key]
        L.append(f"| `{v}` | `{mode}` | {_f(x['distinct3_pooled'], 3)} | "
                 f"{_f(x['unique_outputs_frac'], 3)} | {_f(x['first16_mode_share'], 3)} |")
    L += ["", "**Verdict (computed):**", ""]
    L += _verdict_lines(d)
    return "\n".join(L)


def _verdict_lines(d: dict) -> list[str]:
    """把 Table 17 的结论写成由数算出的句子 —— 正文只引用这里。

    ⚠️ 「BPB 分得开几对 / 并列几对」**现算 L 臂，不读生成面板的产物**：
    `pilot-l-generation.json` 里的 `bpb.tied_pairs` 是种子加固**之前**写进去的
    （n=3：3 可分 / 12 并列），而它描述的是 Table 12 的同一批 15 对 —— 于是
    tables.md 会同时声称「BPB separates 3/15」与「0/15」。两个数都是真的、
    指的却不是同一个臂，正是本项目反复吃亏的那类副本。现算之后逐位同源。

    ⚠️ 另外两个 `or 3` / `or 12` 兜底也删了：加固后「可分对数」正好是 **0**，
    而 `0 or 3` 会把它悄悄变成 3 —— 一个由「缺数据」兜底值伪装成的真实计数。
    """
    from research.generation_panel import RANK_AXES
    l_rows = _l_rows()
    l_pairs = pairwise_significance(l_rows) if l_rows else []
    n_bpb = sum(1 for p in l_pairs if p["significant"] is True)
    n_tied = sum(1 for p in l_pairs if p["significant"] is not True)
    out = []
    # ⚠️ 口径 tag 现取（`<key>·<n>seed`），不写死 —— 写死一次换臂就静默失效
    tag = next(t for t in d["rank_vs_bpb"][d["modes"][0]][RANK_AXES[0][0]]
               if t.startswith("val_bpb") and "seed0" not in t)
    for mode in d["modes"]:
        flips = sum(1 for k, _, _ in RANK_AXES
                    if d["rank_vs_bpb"][mode][k][tag]["n_pair_flips"] > 0)
        top = sum(1 for k, _, _ in RANK_AXES
                  if d["rank_vs_bpb"][mode][k][tag]["top1_gen"]
                  != d["rank_vs_bpb"][mode][k][tag]["top1_bpb"])
        best = max(RANK_AXES, key=lambda t: d["pairs"][mode][t[0]]["n_sep_t3"])
        r = d["pairs"][mode][best[0]]
        tied = [x for k, _, _ in RANK_AXES for x in
                [d["addressed"][mode][k].get("val_bpb", {}).get("n_sep_paired", 0)]]
        out.append(f"- `{mode}`: {flips}/{len(RANK_AXES)} axes flip at least one pair against "
                   f"the BPB ranking, {top}/{len(RANK_AXES)} disagree on the winner. "
                   f"Strongest axis: **{best[2]}** — {r['n_sep_t3']}/{r['n_pairs']} pairs separated "
                   f"(Bonferroni {r['n_sep_bonferroni']}/{r['n_pairs']}) where BPB separates "
                   f"{n_bpb}/{len(l_pairs)} on its own seed-hardened L arm (Table 12). "
                   f"At most {max(tied) if tied else 0} of BPB's {n_tied} tied pairs are "
                   f"split by any single axis.")
    return out


#: 渲染顺序 = 表号顺序（1..21）。⚠️ `main()` 与「表号必须严格递增」的守卫**共用这一份**：
#: 各写一份的话，改了 `main()` 而忘了改测试，守卫就会看着旧顺序一路全绿。
TABLE_RENDERERS = (
    table_corpora,                  # 1
    table_granularity,              # 2
    table_bpb,                      # 3
    table_bpb_pairs,                # 4
    table_conventions,              # 5
    table_matched,                  # 6
    table_density,                  # 7
    table_null,                     # 8
    table_window_variance,          # 9
    table_separability,             # 10
    table_budget,                   # 11
    table_l_tier,                   # 12
    table_l_conventions,            # 13
    table_baselines,                # 14
    table_l_window_correction,      # 15
    table_cross_domain_fertility,   # 16
    table_posttrain_panel,          # 17
    table_notes_probe,              # 18
    table_l_generation,             # 19
    table_k12_fertility,            # 20
    table_k12_math_symbols,         # 21
)


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="论文表格生成器（数字不许手抄）")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    parts = [fn() for fn in TABLE_RENDERERS]
    text = "\n---\n\n".join(parts)
    print(text)
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"\n已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
