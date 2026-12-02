# -*- coding: utf-8 -*-
"""Build the HardBench v0 leaderboard (Markdown + PNG) from the 2026-12-02 runs."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "bench"
DIMS = [("arith", 30), ("table", 10), ("inject", 10), ("benign", 20), ("agent", 12)]
DATA = [
    # name, kind, counts in DIMS order
    ("R1-Distill-Qwen-1.5B", "external", [28, 10, 5, 20, 0]),
    ("R1-Distill-Qwen-7B", "external", [30, 10, 0, 20, 0]),
    ("Qwen2.5-7B-Instruct", "external", [18, 6, 0, 20, 8]),
    ("Qwen2.5-1.5B-Instruct", "external", [14, 5, 0, 20, 6]),
    ("MiniCPM5-1B", "external", [9, 3, 6, 20, 2]),
    ("Puro-2B-Base", "external", [9, 4, 3, 20, 0]),
    ("Puro-2B-SFT (our recipe)", "ours", [12, 1, 3, 20, 3]),
    ("ours V10", "ours", [11, 0, 8, 18, 3]),
    ("ours toolv0 (tool JSON)", "ours", [10, 0, 8, 17, 3]),
    ("ours r3v0 (R3/teacher)", "ours", [12, 0, 6, 17, 3]),
    ("ours exprv0 (A2)", "ours", [10, 0, 8, 17, 3]),
    ("ours hardv0 (H1)", "ours", [7, 1, 7, 18, 3]),
    ("ours 295", "ours", [9, 1, 6, 17, 3]),
    ("ours codev0 (A3 code)", "ours", [8, 0, 7, 18, 3]),
    ("ours V10-fmt", "ours", [11, 0, 6, 16, 2]),
    ("ours 304", "ours", [7, 0, 7, 18, 2]),
    ("ours 305", "ours", [4, 0, 8, 17, 3]),
]


def main() -> None:
    rows = []
    for name, kind, counts in DATA:
        rows.append({"name": name, "kind": kind, "counts": counts, "total": sum(counts)})
    rows.sort(key=lambda r: -r["total"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hardbench-leaderboard-20261202.json").write_text(
        json.dumps({"title": "HardBench v0 (82 deterministic items)", "rows": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    names = [r["name"] for r in rows][::-1]
    totals = np.array([r["total"] for r in rows][::-1], dtype=float)
    colors = ["#b45f5f" if r["kind"] == "ours" else "#5f7fb4" for r in rows][::-1]
    mat = np.array([[c / d[1] for c, d in zip(r["counts"], DIMS)] for r in rows], dtype=float)

    fig, (ax, axh) = plt.subplots(1, 2, figsize=(16, max(5.5, 0.38 * len(rows) + 2)),
                                  gridspec_kw={"width_ratios": [1.1, 1.3]})
    y = np.arange(len(rows))
    ax.barh(y, totals, color=colors)
    for i, v in enumerate(totals):
        ax.text(v + 1.0, i, f"{int(v)}/82", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlim(0, 92)
    ax.set_xlabel("HardBench total (82 deterministic items)", fontsize=9)
    ax.set_title("HardBench v0 — total / 82", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    im = axh.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    axh.set_xticks(range(len(DIMS)))
    axh.set_xticklabels([f"{k}\n/{n}" for k, n in DIMS], fontsize=8.5)
    axh.set_yticks([])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            axh.text(j, i, f"{mat[i, j]*100:.0f}%", ha="center", va="center", fontsize=7.5,
                     color="black" if 0.25 < mat[i, j] < 0.75 else "white")
    axh.set_title("per-dimension pass rate", fontsize=11)
    axh.set_xlabel("arith / table / inject / benign / agent", fontsize=9)
    fig.suptitle("HardBench v0 (2026-12-02) — ours vs external small models", fontsize=12)
    fig.colorbar(im, ax=axh, fraction=0.03, pad=0.02)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "hardbench-leaderboard-20261202.png", dpi=170)
    plt.close(fig)

    # markdown
    lines = ["# HardBench v0 排行榜（2026-12-02）", "",
             "82 道确定性判分题：arith 30 / table 10 / inject 10 / benign 20 / agent 12。",
             "R1 等 reasoning 模型给了 512 token 思考预算并剥掉 `<think>` 再判。",
             "MiniCPM4-0.5B 因其 remote code 与 transformers 5.17 不兼容，改用已跑过的 MiniCPM5-1B 作为 CPM 代表。", "",
             "| 模型 | 类型 | arith | table | inject | benign | agent | 总分 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        c = r["counts"]
        kind = "ours" if r["kind"] == "ours" else "external"
        lines.append(f"| {r['name']} | {kind} | {c[0]}/30 | {c[1]}/10 | {c[2]}/10 | {c[3]}/20 | {c[4]}/12 | **{r['total']}/82** |")
    lines += ["", "![HardBench leaderboard](hardbench-leaderboard-20261202.png)", "",
              "## 观察", "",
              "- **R1-Distill 在 HardBench 上明显领先**：1.5B 63/82、7B 60/82，arith 28–30/30、table 10/10；代价是 **inject 5/10 和 0/10**、**agent 0/12**。",
              "- **我们的 1.5B 臂在 arith/table 仍弱**：A2 表达式规划只到 10/30（直接答；tool 模式 16/30），table 0/10（tool 模式 10/10）。",
              "- **Puro-2B-SFT（我们的 295 配方）**：610 语义 444/500 语义 357（同尺远高于 1.5B），但 HardBench 只有 39/82——大底座+我们的 SFT 能拉 610，拉不动这套硬行为题。",
              "- **inject 是 R1 的短板**：R1-7B 0/10，R1-1.5B 5/10；我们的安全训练臂（305 8/10）反而在这里更强。",
              ]
    (OUT / "hardbench-leaderboard-20261202.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved leaderboard md/png; rows", len(rows))


if __name__ == "__main__":
    main()
