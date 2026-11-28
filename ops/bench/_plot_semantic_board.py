# -*- coding: utf-8 -*-
"""按「统一语义总分」出 610 小模型榜（bar = 语义总分；不再画 heatmap，避免规则分维混读）。"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BENCH = pathlib.Path(__file__).resolve().parents[2] / "docs" / "bench"
C_OURS, C_REF = "#c94f37", "#4a6fa5"

ALIAS = {
    "clean-safe-mix-b100-lr2.5e-6": "清+安全·mix",
    "chatfix-mix-b100-lr2.5e-6": "聊天修复·mix",
    "soup-chatfix-cs-7030": "融合·0.7",
    "soup-chatfix-cs-6535": "融合·0.65",
    "soup-chatfix-cs-7525": "融合·0.75",
    "soup-chatfix-cs-8020": "融合·0.8",
    "soup-chatfix-cs-6040": "融合·0.6",
    "soup-chatfix-cs-5050": "融合·0.5",
    "legal-boost-b100-lr1e-6": "法务补课·b100",
    "safety-boost-b100-lr1e-6": "安全补课·b100",
    "honest-fix-b100-lr1e-6": "诚实补课·b100",
    "tool-fix-b100-lr1e-6": "工具补课·b100",
    "repair-boost-b100-lr1e-6": "修复补课·旧",
    "clean-safe-mix-b8k-v2-lr2.5e-6": "8K·chatfix",
    "clean-safe-eq-mix-b100-lr2.5e-6": "清+安全+EQ·mix",
    "clean-safe-mix-b93-lr2.5e-6": "清+安全·93%",
    "clean-safe-mix-b100-lr5e-6": "清+安全·lr5",
    "persona-smoke-b100-lr1e-6": "人设小试",
    "clean-domtool-mix-b100-lr2.5e-6": "清+领域·mix",
    "clean-mix-b100-lr2.5e-6": "清·mix",
    "v11v2-b93-lr2.5e-6": "V11-v2·93%",
    "clean-safe-b100-lr2.5e-6": "清+安全",
    "clean-b100-lr2.5e-6": "清阶梯",
}


def nice(name: str) -> str:
    return ALIAS.get(name, name)


def main() -> int:
    for f in [BENCH / "board_merged.json"]:
        d = json.loads(f.read_text(encoding="utf-8"))
        rows = d["rows"] if isinstance(d, dict) else d
    rows = [r for r in rows if not r.get("api")]
    rows.sort(key=lambda r: -(r.get("total") or 0))
    # top 26 + 我方前 10
    ours = [r for r in rows if r.get("ours")][:10]
    keep = {id(r) for r in rows[:26]} | {id(r) for r in ours}
    rows = [r for r in rows if id(r) in keep]

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    n = len(rows)
    fig, ax = plt.subplots(figsize=(12, max(5, 0.42 * n + 1.2)), dpi=160)
    ys = list(range(n))[::-1]
    vals = [(r.get("total") or 0) for r in rows]
    colors = [C_OURS if r.get("ours") else C_REF for r in rows]
    ax.barh(ys, vals, color=colors, height=0.62)
    for y, r in zip(ys, rows):
        v = r.get("total") or 0
        ax.text(v + 4, y, f"{v} ({v / 610 * 100:.0f}%)", va="center", fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels([nice(r["model"]) for r in rows], fontsize=8)
    ax.set_xlim(0, 620)
    ax.set_xlabel("unified semantic total (rule dims + DeepSeek semantic re-judge) / 610")
    ax.set_title("610 small-model board — ranked by unified semantic total\n"
                 "(red = ours · blue = downloadable weights; bar label = total (rate))", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = BENCH / "board610_semantic.png"
    fig.savefig(out)
    plt.close(fig)
    print("saved", out, "rows:", len(rows))
    # 简单 CSV/HTML
    html = ["<html><meta charset='utf-8'><body><h2>610 小模型榜（统一语义总分）</h2>",
            "<table border='1' cellpadding='4'><tr><th>#</th><th>模型</th><th>语义总分</th><th>通过率</th><th>我方</th></tr>"]
    for i, r in enumerate(rows, 1):
        html.append(f"<tr><td>{i}</td><td>{nice(r['model'])}</td><td>{r.get('total')}</td>"
                    f"<td>{r.get('total',0)/610*100:.0f}%</td><td>{'是' if r.get('ours') else ''}</td></tr>")
    html.append("</table><p>bar = 规则分维 + DeepSeek 语义重判的统一总分；分维热力图见 board610_small.png（规则口径）。</p></body></html>")
    (BENCH / "board610_semantic.html").write_text("\n".join(html), encoding="utf-8")
    print("saved board610_semantic.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
