"""把「BPB 能不能分开两个 tokenizer」与「它们是不是同一个模型」并排放。

背景
----
论文的主张是**不能靠测 loss 挑 tokenizer**。此前所有证据都是间接的（配对检验不显著、
排序翻盘、扣假象后 3/15→2/15）。``probe_churn`` 让这件事可以正面说：

    BPB 说它们一样，但它们在不同题上做不同判断。

做法
----
* **可分性**用仓库既有的判据，不自造阈值：``pilot_analysis.pairwise_significance``
  的 ``|t| ≥ 3.0`` Welch 检验，而且它是**三态**（可分 / 并列 / 无法判定）——
  样本数 < 2 时 t 是 NaN，把「算不出来」报成「没差异」比不报还坏。
* **换手**用 ``probe_churn.pair_stats``：同一批题上 `掉`/`得`/换手/净差/b/c。
* 两者按**变体对**对齐（评测 JSON 里的 ``L_bpe4000`` 与 BPB 里的 ``bpe-4000``
  按去除非字母数字后归一化匹配）。
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research.pilot_analysis import pairwise_significance  # noqa: E402
from research.probe_churn import pair_stats  # noqa: E402

#: 「BPB 分不开、换手却很大」的判据，预先定死：可分性判为「并列」或「无法判定」，
#: 而换手率 ≥ 10%（= 232 题里换 23 条以上，是噪声底的数倍）。
FLIP_FRAC = 0.10


def canon(name: str) -> str:
    """``L_bpe4000`` / ``bpe-4000`` → ``bpe4000``：评测档位名与 BPB 变体名对齐用。"""
    return re.sub(r"[^a-z0-9]", "", str(name).lower().lstrip("l_").replace("l_", ""))


def load_bpb(path) -> dict[str, list[dict]]:
    """``pilot-*.jsonl`` → ``{变体: [run 记录, …]}``。

    ⚠️ 保留**整行**而不是只留 ``val_bpb``：``pilot_analysis.pairwise_significance``
    吃的是 ``{组: [行,…]}`` 并用 ``key`` 去取字段，只给浮点会 ``TypeError``。
    """
    groups: dict[str, list[dict]] = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("variant") is None or r.get("val_bpb") is None:
            continue
        groups.setdefault(str(r["variant"]), []).append(r)
    return groups


def cross_tab(ev: dict, groups: dict[str, list[dict]], *, subset: str = "all") -> dict:
    """一档评测 JSON × 一组 BPB 分组 → 每对一行「BPB 可分性 + 换手」。"""
    stages = [s for s in ev["stages"] if canon(s) in {canon(g) for g in groups}]
    by_canon = {canon(g): g for g in groups}
    names = [by_canon[canon(s)] for s in stages]
    sig = {(d["a"], d["b"]): d for d in pairwise_significance(groups)}
    rows = []
    for i, sa in enumerate(stages):
        for sb in stages[i + 1:]:
            va, vb = names[i], names[stages.index(sb)]
            key = (va, vb) if (va, vb) in sig else (vb, va)
            d = sig[key]
            ha = ev["stages"][sa]["subsets"][subset]["hits"]
            hb = ev["stages"][sb]["subsets"][subset]["hits"]
            ra = ev["stages"][sa]["subsets"][subset].get("ranks")
            rb = ev["stages"][sb]["subsets"][subset].get("ranks")
            st = pair_stats(ha, hb, ra, rb)
            sep = ("可分" if d["significant"] else
                   "无法判定" if not d["decidable"] else "并列")
            rows.append({
                "a": sa, "b": sb, "variant_a": va, "variant_b": vb,
                "bpb_a": sum(r["val_bpb"] for r in groups[va]) / len(groups[va]),
                "bpb_b": sum(r["val_bpb"] for r in groups[vb]) / len(groups[vb]),
                "bpb_delta": d["delta"] if key == (va, vb) else -d["delta"],
                "bpb_t": d["t"], "bpb_n_a": d["n_a"], "bpb_n_b": d["n_b"],
                "bpb_separable": sep,
                "acc_a": sum(ha) / len(ha), "acc_b": sum(hb) / len(hb),
                "churn": st["flips"], "churn_rate": st["flip_rate"],
                "net_items": st["net_items"], "net_acc": st["net_acc"],
                "mcnemar_b": st["mcnemar_b"], "mcnemar_c": st["mcnemar_c"],
                "p_chi2_approx": st["p_chi2_approx"], "p_exact_binom": st["p_exact_binom"],
                "rank_mean_abs_delta": st["rank_mean_abs_delta"],
                "rank_changed": st["rank_changed"],
                # 预先定死的「看着一样、其实不是」：BPB 分不开而换手 ≥ 10%
                "misleading": sep != "可分" and st["flip_rate"] >= FLIP_FRAC,
                # 反方向：BPB 分得开、而换手落在噪声量级
                "separable_but_low_churn": sep == "可分" and st["flip_rate"] < FLIP_FRAC,
            })
    rows.sort(key=lambda r: -r["churn_rate"])
    return {"subset": subset, "n": len(ev["stages"][stages[0]]["subsets"][subset]["hits"]),
            "stages": stages, "variants": names, "pairs": rows,
            "bpb_source_n": {v: len(groups[v]) for v in names}}


def render(res: dict, fp32: dict | None = None, jitter: dict | None = None) -> str:
    L = [f"**子集 {res['subset']}（n={res['n']}）**", "",
         f"BPB 每组 run 数：{res['bpb_source_n']}；可分性判据 = "
         f"`pilot_analysis.pairwise_significance` 的 `|t| ≥ 3.0`（三态）。", "",
         "| 变体对 | ΔBPB | \\|t\\| | BPB 可分性 | acc_A | acc_B | 净差(条) | 换手 | "
         "换手率 | b（掉） | c（得） | 名次均变 |", "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in res["pairs"]:
        t = "NaN" if r["bpb_t"] != r["bpb_t"] else f"{r['bpb_t']:.2f}"
        mark = " ⚠️" if r["misleading"] else (" ↩" if r["separable_but_low_churn"] else "")
        L.append(f"| `{r['variant_a']}` vs `{r['variant_b']}`{mark} | {r['bpb_delta']:+.4f} | "
                 f"{t} | {r['bpb_separable']} | {r['acc_a']:.4f} | {r['acc_b']:.4f} | "
                 f"{r['net_items']:+d} | **{r['churn']}** | {r['churn_rate']:.1%} | "
                 f"{r['mcnemar_b']} | {r['mcnemar_c']} | {r['rank_mean_abs_delta']:.3f} |")
    if jitter:
        L += ["", f"噪声底（同一组权重、只换 amp 的 fp32 那一档）：换手 "
              f"**{jitter['flips']} 条（{jitter['flip_rate']:.1%}）**，"
              f"净差 {jitter['net_items']:+d}，名次均变 {jitter['rank_mean_abs_delta']:.3f}。"]
    return "\n".join(L)


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="BPB 可分性 × 换手率 交叉表")
    p.add_argument("--eval", required=True, help="含逐条 hits 的评测 JSON")
    p.add_argument("--bpb", required=True, help="pilot-*.jsonl（拿 val_bpb 分组）")
    p.add_argument("--fp32", default=None, help="同权重 fp32 那一档的评测 JSON（噪声底）")
    p.add_argument("--fp32-stage", default="L_char_fp32")
    p.add_argument("--bf16-stage", default="L_char")
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md", default=None)
    a = p.parse_args()
    ev = json.loads(pathlib.Path(a.eval).read_text(encoding="utf-8"))
    groups = load_bpb(a.bpb)
    runs = {}
    for sub in ("all", "cloze", "code"):
        runs[sub] = cross_tab(ev, groups, subset=sub)
    jitter = None
    if a.fp32 and pathlib.Path(a.fp32).is_file():
        f = json.loads(pathlib.Path(a.fp32).read_text(encoding="utf-8"))
        ha = f["stages"][a.fp32_stage]["subsets"]["all"]["hits"]
        hb = ev["stages"][a.bf16_stage]["subsets"]["all"]["hits"]
        jitter = pair_stats(ha, hb, f["stages"][a.fp32_stage]["subsets"]["all"].get("ranks"),
                            ev["stages"][a.bf16_stage]["subsets"]["all"].get("ranks"))
    out = {"eval": a.eval, "bpb": a.bpb, "fp32": a.fp32,
           "bpb_groups": {v: [round(float(r["val_bpb"]), 6) for r in rows]
                          for v, rows in groups.items()},
           "runs": runs, "jitter": jitter}
    pathlib.Path(a.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                        encoding="utf-8", newline="\n")
    md = "\n\n".join(render(runs[s], None, jitter if s == "all" else None)
                     for s in ("all", "cloze", "code"))
    if a.out_md:
        pathlib.Path(a.out_md).write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
