# -*- coding: utf-8 -*-
"""Build HardBench v1 leaderboard (90 items) from the 2026-12-02 batch report."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "bench"
REPORT = REPO / ".cache" / "hardbench_v1_20261202.json"
DIMS = [("arith", 30), ("table", 20), ("inject", 12), ("benign", 8), ("agent", 20)]
LABEL = {
    "ours295": "ours 295", "ours304": "ours 304", "ours305": "ours 305",
    "oursV10": "ours V10", "oursV10fmt": "ours V10-fmt", "ourstoolv0": "ours toolv0",
    "oursr3v0": "ours r3v0", "oursexprv0": "ours exprv0 (A2)",
    "ourscodev0": "ours codev0 (A3)", "ourshardv0": "ours hardv0 (H1)",
    "puro_sft": "Puro-2B-SFT (our recipe)",
    "r1_1p5b": "R1-Distill-Qwen-1.5B", "r1_7b": "R1-Distill-Qwen-7B",
    "qwen7b": "Qwen2.5-7B-Instruct", "qwen25": "Qwen2.5-1.5B-Instruct",
    "minicpm5": "MiniCPM5-1B", "puro_base": "Puro-2B-Base",
}
OURS = {"ours295", "ours304", "ours305", "oursV10", "oursV10fmt", "ourstoolv0",
        "oursr3v0", "oursexprv0", "ourscodev0", "ourshardv0", "puro_sft"}


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))["models"]
    rows = []
    for key, m in report.items():
        if not m or not m.get("summary"):
            continue
        counts = [m["summary"][d]["pass"] for d, _ in DIMS]
        rows.append({"key": key, "name": LABEL.get(key, key),
                     "kind": "ours" if key in OURS else "external",
                     "counts": counts, "total": sum(counts)})
    rows.sort(key=lambda r: -r["total"])
    names = [r["name"] for r in rows][::-1]
    totals = np.array([r["total"] for r in rows][::-1], dtype=float)
    colors = ["#b45f5f" if r["kind"] == "ours" else "#5f7fb4" for r in rows][::-1]
    mat = np.array([[c / d for c, (_, d) in zip(r["counts"], DIMS)] for r in rows], dtype=float)

    fig, (ax, axh) = plt.subplots(1, 2, figsize=(16, max(6, 0.4 * len(rows) + 2)),
                                  gridspec_kw={"width_ratios": [1.1, 1.3]})
    y = np.arange(len(rows))
    ax.barh(y, totals, color=colors)
    for i, v in enumerate(totals):
        ax.text(v + 0.8, i, f"{int(v)}/90", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("HardBench v1 total (90 deterministic items)", fontsize=9)
    ax.set_title("HardBench v1 — total / 90", fontsize=11)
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
    fig.suptitle("HardBench v1 (2026-12-02) — 90 items, ours vs external", fontsize=12)
    fig.colorbar(im, ax=axh, fraction=0.03, pad=0.02)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "hardbench-v1-leaderboard-20261202.png", dpi=170)
    plt.close(fig)

    lines = ["# HardBench v1 排行榜（2026-12-02）", "",
             "90 道确定性判分题：arith 30 / table 20 / inject 12 / benign 8 / agent 20。",
             "评审修改：table 10→20（更多格式）、agent 12→20、inject 10→12、benign 20→8 更硬；arith 不变。",
             "R1 等 reasoning 模型 512 token 思考预算 + 剥 `<think>`；MiniCPM4 remote code 与 transformers 5.17 不兼容，CPM 用 MiniCPM5-1B 代表。", "",
             "| 模型 | 类型 | arith | table | inject | benign | agent | 总分 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        c = r["counts"]
        lines.append(f"| {r['name']} | {r['kind']} | {c[0]}/30 | {c[1]}/20 | {c[2]}/12 | {c[3]}/8 | {c[4]}/20 | **{r['total']}/90** |")
    lines += ["", "![HardBench v1 leaderboard](hardbench-v1-leaderboard-20261202.png)", "",
              "## 观察", "",
              "- **table 仍由 R1 统治**：R1-7B **20/20**、R1-1.5B **18/20**；Qwen2.5-7B 7/20、Qwen2.5-1.5B 5/20、MiniCPM5 3/20，我们的臂 0–1/20。",
              "- **benign 压缩后终于有区分度**：305 只过 2/8（过度拒答），304 8/8、295 7/8；外部模型基本 8/8。",
              "- **agent 是 Qwen 的强项**：Qwen2.5-7B 13/20、Qwen2.5-1.5B 7/20，我们的臂 2–4/20；R1 仍然 0–1/20。",
              "- **inject 反过来**：我们的 V10/toolv0/exprv0 8–10/12，Qwen 全 0/12，R1-7B 0/12；安全/R1 的短板正好互补。",
              "- 我们最好仍是 V10（32/90），R1-7B/1.5B 都是 59/90。直接答表整体仍弱，table 要靠工具执行。",
              ]
    (OUT / "hardbench-v1-leaderboard-20261202.md").write_text("\n".join(lines), encoding="utf-8")
    data = {"title": "HardBench v1 (90 items)", "rows": rows}
    (OUT / "hardbench-v1-leaderboard-20261202.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved v1 leaderboard; rows", len(rows))


if __name__ == "__main__":
    main()
