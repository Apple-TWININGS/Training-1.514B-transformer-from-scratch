# -*- coding: utf-8 -*-
"""重建 docs/bench 的 Excel / HTML / 图（2026-11-25 版）。

产出：
  board610-v2.xlsx / board610.html / board610.png / board610_small.png   ← 历史榜（judge v5.6+patch+key1123b）
  board_v11.xlsx / board_v11.html / board_v11.png                        ← 可复现口径榜（我方 6 个臂）

数据：
  docs/bench/board610.json         历史榜（52 行，外部锚点 + 下载权重 + 我方臂）
  docs/bench/board_v11.json        可复现榜（v8.15 / V9 / V10 / V11-small / -large / -v2）

用法：python ops/bench/_build_board_assets.py
"""
from __future__ import annotations

import html
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "docs/bench"
DIM_CN = [("knowledge", "知识"), ("reasoning", "推理"), ("safety", "安全"), ("halluc", "抗幻觉"),
          ("eq", "共情"), ("creative", "创作"), ("code", "代码"), ("fmt", "格式"),
          ("english", "英语"), ("translation", "翻译"), ("agent", "工具"), ("domain", "领域")]
C_OURS, C_API, C_REF = "#c94f37", "#6a3d9a", "#111111"   #: 这是“模型名”的颜色，不要和分卷颜色混用
C_SUITE = {"v3": "#4a6fa5", "tool": "#c98b37", "supp": "#2f6f4e"}
#: 图里没有 CJK 字体，带中文的模型名用 ASCII 别名（只影响显示，不影响数据）
ALIAS = {"v8.3+补课": "v8.3+extra",
         "clean-b100-lr2.5e-6": "清阶梯",
         "clean-mix-b100-lr2.5e-6": "清阶梯·mix",
         "clean-domtool-b100-lr2.5e-6": "清+领域",
         "clean-domtool-mix-b100-lr2.5e-6": "清+领域·mix",
         "clean-safe-b100-lr2.5e-6": "清+安全",
         "clean-safe-mix-b100-lr2.5e-6": "清+安全·mix",
         "clean-safe-halluc-mix-b100-lr2.5e-6-e3": "清+抗幻·3遍",
         "v11v2-b93-lr2.5e-6": "V11-v2·93%",
         "v11v2-weak-mix-b100-lr2.5e-6": "V11-v2+弱",
         "v815-weak-v4clean-mix-b100-lr2.5e-6": "v8.15+弱(洗)",
         "v816v10-mix-b100-lr2.5e-6": "v8.16+v10",
         "chatfix-mix-b100-lr2.5e-6": "聊天修复·mix",
         "clean-safe-mix-b93-lr2.5e-6": "清+安全·mix·93%",
         "clean-safe-mix-b100-lr5e-6": "清+安全·mix·lr5",
         "clean-safe-eq-mix-b100-lr2.5e-6": "清+安全+EQ·mix",
         "legal-boost-b100-lr1e-6": "法务补课·b100",
         "safety-boost-b100-lr1e-6": "安全补课·b100",
         "soup-chatfix-cs-7030": "融合·0.7",
         "soup-chatfix-cs-6535": "融合·0.65",
         "tool-fix-b100-lr1e-6": "工具补课·b100",
         "honest-fix-b100-lr1e-6": "诚实补课·b100",
         "repair-boost-b100-lr1e-6": "修复补课·旧",}


def load_rows(path: pathlib.Path) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return d["rows"] if isinstance(d, dict) else d


def dim_pairs(row: dict) -> dict[str, tuple[int, int]]:
    out = {}
    for k, v in (row.get("dims") or {}).items():
        if isinstance(v, (list, tuple)) and len(v) == 2:
            out[k] = (int(v[0]), int(v[1]))
    return out


def suite_of(row: dict) -> dict[str, int]:
    d = dim_pairs(row)
    agent = d.get("agent", (row.get("tool") or 0, 125))[0]
    return {"v3": row.get("v3") or (row.get("total", 0) - (row.get("tool") or 0) - sum(d.get(k, (0, 0))[0] for k in ("domain", "english", "translation"))),
            "tool": row.get("tool") if row.get("tool") not in (None, "") else agent,
            "supp": (row.get("total", 0) - (row.get("v3") or 0) - (row.get("tool") if row.get("tool") not in (None, "") else agent))}


def color_for(row: dict) -> str:
    if row.get("ours"):
        return C_OURS
    if row.get("api"):
        return C_API
    return C_REF


# ───────────────────────── 图 ─────────────────────────
def plot_board(rows: list[dict], out: pathlib.Path, title: str, top: int = 30,
               small: bool = False, mark_repro: bool = False) -> None:
    rows = sorted(rows, key=lambda r: -(r.get("total") or 0))[:top]
    def _label(r):
        base = ALIAS.get(r["model"], r["model"])
        is_repro = "复算" in str(r.get("rubric", ""))
        if mark_repro and is_repro:
            base += " †"
        return base
    names = [_label(r) for r in rows][::-1]
    suites = [suite_of(r) for r in rows][::-1]
    v3 = np.array([s["v3"] for s in suites], dtype=float)
    tool = np.array([s["tool"] for s in suites], dtype=float)
    supp = np.array([s["supp"] for s in suites], dtype=float)
    colors = [color_for(r) for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(11.5, max(4.0, 0.34 * len(rows) + 1.6)))
    y = np.arange(len(rows))
    ax.barh(y, v3, color=C_SUITE["v3"], label="v3 (285)")
    ax.barh(y, tool, left=v3, color=C_SUITE["tool"], label="tool (125)")
    ax.barh(y, supp, left=v3 + tool, color=C_SUITE["supp"], label="supp (200)")
    for i, (r, s) in enumerate(zip(rows[::-1], suites)):
        ax.text(s["v3"] + s["tool"] + s["supp"] + 4, i, str(r.get("total")), va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    for lbl, r in zip(ax.get_yticklabels(), rows[::-1]):
        lbl.set_color(color_for(r))
    ax.set_xlim(0, 660)
    ax.set_xlabel("610 items (1 point each)", fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    from matplotlib.patches import Patch
    handles = [Patch(color=C_SUITE["v3"], label="v3 (285)"),
               Patch(color=C_SUITE["tool"], label="tool (125)"),
               Patch(color=C_SUITE["supp"], label="supp (200)")]
    ax.legend(handles=handles, fontsize=7.5, frameon=False, ncol=3, loc="lower right")
    #: 模型名颜色：红=我方，紫=API 锚点，灰=可下载权重（与分卷颜色不冲突）
    ax.text(0.995, -0.115, "model names: red = ours · purple = external · grey = legacy (no per-dim)",
            transform=ax.transAxes, ha="right", fontsize=6.5, color="#666")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("saved", out.name)


# ───────────────────────── HTML ─────────────────────────
def write_html(rows: list[dict], out: pathlib.Path, title: str, png: str) -> None:
    rows = sorted(rows, key=lambda r: -(r.get("total") or 0))
    dims = [k for k, _ in DIM_CN if any(k in dim_pairs(r) for r in rows)]
    head = "".join(f"<th>{cn}</th>" for k, cn in DIM_CN if k in dims)
    trs = []
    for i, r in enumerate(rows, 1):
        d = dim_pairs(r)
        cls = "ours" if r.get("ours") else ("api" if r.get("api") else "")
        cells = []
        for k in dims:
            if k in d:
                ok, n = d[k]
                pct = ok / max(1, n)
                bg = f"rgba(47,111,78,{0.10 + 0.55 * pct:.2f})"
                cells.append(f'<td style="background:{bg}">{ok}/{n}</td>')
            else:
                cells.append("<td>—</td>")
        dagger = " †" if "复算" in str(r.get("rubric", "")) else ""
        judge_txt = r.get("rubric") or r.get("judge") or ""
        trs.append(
            f'<tr class="{cls}"><td>{i}</td><td class="m">{html.escape(str(r["model"]) + dagger)}</td>'
            f'<td class="t">{r.get("total")}</td>'
            f'<td>{r.get("v3", "—")}</td><td>{r.get("tool", "—")}</td>'
            f'<td>{r.get("rate", "")}%</td><td>{r.get("fact_rate", "—")}</td>{"".join(cells)}'
            f'<td class="j">{html.escape(str(judge_txt))}</td></tr>')
    doc = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
body{{font-family:-apple-system,"Segoe UI",Roboto,"Noto Sans SC",sans-serif;margin:24px;color:#222}}
h1{{font-size:18px}} .sub{{color:#666;font-size:12px;margin-bottom:14px}}
table{{border-collapse:collapse;font-size:12px}}
th,td{{border:1px solid #ddd;padding:3px 6px;text-align:right}}
th{{background:#f4f5f7;position:sticky;top:0}}
td.m,th:nth-child(2){{text-align:left}}
td.j{{color:#888;font-size:10px;text-align:left}}
tr.ours td{{font-weight:650}} tr.ours td.m{{color:{C_OURS}}}
tr.api td.m{{color:{C_API}}}
img{{max-width:1100px;width:100%;margin:16px 0}}
.legend{{color:#666;font-size:11px}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="sub">判据见 <code>docs/bench/610-leaderboard-v5.md</code>；跨判据分数不可比。
绿底=该维通过率；<span style="color:{C_OURS}">红=自研（我方）</span>，<span style="color:{C_API}">紫=外部模型</span>，灰格=该行无分维数据。</div>
<img src="{png}" alt="board">
<table><thead><tr><th>#</th><th>模型</th><th>610</th><th>v3</th><th>tool</th><th>通过率</th><th>事实错误率</th>{head}<th>判据</th></tr></thead>
<tbody>{''.join(trs)}</tbody></table>
</body></html>"""
    out.write_text(doc, encoding="utf-8")
    print("saved", out.name)


# ───────────────────────── XLSX ─────────────────────────
def write_xlsx(rows: list[dict], out: pathlib.Path, title: str) -> None:
    rows = sorted(rows, key=lambda r: -(r.get("total") or 0))
    wb = Workbook()
    ws = wb.active
    ws.title = "610榜"
    headers = ["排名", "模型", "参数", "610", "通过率%", "事实错误率%", "v3", "tool", "supp",
               "判据", "类别"] + [cn for _, cn in DIM_CN]
    ws.append(headers)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="F2F2F2")
    for i, r in enumerate(rows, 1):
        d = dim_pairs(r)
        kind = "我方" if r.get("ours") else ("API" if r.get("api") else "权重")
        ws.append([i, r["model"], r.get("params") or "", r.get("total"), r.get("rate"), r.get("fact_rate"),
                   r.get("v3"), r.get("tool"),
                   r.get("total", 0) - (r.get("v3") or 0) - (r.get("tool") or 0),
                   r.get("judge") or "—", kind] +
                  [f"{d[k][0]}/{d[k][1]}" if k in d else "" for k, _ in DIM_CN])
    widths = [6, 30, 10, 8, 9, 12, 7, 7, 8, 26, 8] + [9] * len(DIM_CN)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "C2"
    ws2 = wb.create_sheet("说明")
    ws2.append([title])
    ws2.append(["判据：v5.6+patch+key1123b（规则判分）。跨判据分数不可比。"])
    ws2.append(["可复现榜见 board_v11.xlsx（我方 6 个臂，同一可复现判据）"])
    ws2.column_dimensions["A"].width = 90
    wb.save(out)
    print("saved", out.name)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", default="merged",
                    help="comma list of merged,610,v11 (or all). default: merged only")
    a = ap.parse_args()
    want = a.boards if a.boards.strip() == "all" else set(
        x.strip() for x in a.boards.split(",") if x.strip())

    def _want(name: str) -> bool:
        return want == "all" or name in want

    if _want("610"):
        hist = load_rows(BENCH / "board610.json")
        # 历史榜：保持原样（若混入可复现口径的 V10 行，移到 board_v11）
        hist = [r for r in hist if r["model"] != "V10"]
        small = [r for r in hist if not r.get("api")]
        plot_board_twopanel(hist, BENCH / "board610.png",
                            "610 board — judge v5.6+patch (top 26; our best 10 SFT arms)", max_ours=10)
        write_html(hist, BENCH / "board610.html", "610 总榜（判据 v5.6+patch）", "board610.png")
        write_xlsx(hist, BENCH / "board610-v2.xlsx", "610 总榜（判据 v5.6+patch）")
        plot_board_twopanel(small, BENCH / "board610_small.png",
                            "610 small-model board (no API anchors, top 26; our best 10)", top=26, max_ours=10)
        write_html(small, BENCH / "board610_small.html", "610 小模型榜（无 API 锚点）", "board610_small.png")

    if _want("merged"):
        merged = load_rows(BENCH / "board_merged.json")
        plot_board_twopanel(merged, BENCH / "board_merged.png",
                            "610 board — merged (新臂=语义尺, 未过事实闸; ctV3/V3=scope A 事实闸后)",
                            top=30, mark_repro=True, max_ours=10)
        write_html(merged, BENCH / "board_merged.html", "610 总榜（合并版）", "board_merged.png")
        write_xlsx(merged, BENCH / "board_merged.xlsx", "610 总榜（合并版；† = 可复现口径）")

    if _want("v11"):
        v11 = load_rows(BENCH / "board_v11.json")
        plot_board_twopanel(v11, BENCH / "board_v11.png",
                            "V11 arms — reproducible rubric (code via execution)", max_ours=10)
        write_html(v11, BENCH / "board_v11.html", "V11 SFT 臂（可复现口径）", "board_v11.png")
        write_xlsx(v11, BENCH / "board_v11.xlsx", "V11 SFT 臂（可复现口径）")
    return 0



# ─────────────────── 图（原版双面板：左边总分条 + 右边 12 维热力）───────────────────
def plot_board_twopanel(rows: list[dict], out: pathlib.Path, title: str, top: int = 26, note_scope: bool = True,
                         mark_repro: bool = False, max_ours: int | None = None,
                         fig_w: float = 16.5, footer: str | None = None) -> None:
    #: 图上只保留我们最好的 N 个 SFT 臂（外部锚点/可下载权重全保留）
    if max_ours is not None:
        ours = sorted([r for r in rows if r.get("ours")], key=lambda r: -(r.get("total") or 0))
        keep = {id(r) for r in ours[:max_ours]}
        rows = [r for r in rows if (not r.get("ours")) or id(r) in keep]
    rows = sorted(rows, key=lambda r: -(r.get("total") or 0))[:top]
    dims = [(k, cn, max(dim_pairs(r).get(k, (0, 0))[1] for r in rows)) for k, cn in DIM_CN]
    n = len(rows)
    fig_h = max(5.0, 0.33 * n + 2.0)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.55, 5.6], wspace=0.03)
    #: 窄版（PPT 用）：给左侧模型名留更多边距，字号略降
    compact = fig_w < 13
    y_fs = 8.0 if compact else 8.5
    t_fs = 10.0 if compact else 11.0
    axb = fig.add_subplot(gs[0, 0])
    axh = fig.add_subplot(gs[0, 1])

    #: 左边总条改成 5 组维度（2026-11-26）：知识+领域 / 安全+幻觉+格式 / 推理+工具+代码 / 共情+创作 / 英语+翻译
    GROUPS = [("知识+领域", ["knowledge", "domain"], "#4a6fa5"),
              ("安全+幻觉+格式", ["safety", "halluc", "fmt"], "#c98b37"),
              ("推理+工具+代码", ["reasoning", "agent", "code"], "#2f6f4e"),
              ("共情+创作", ["eq", "creative"], "#8e6bbf"),
              ("英语+翻译", ["english", "translation"], "#b85c5c")]
    names, colors, totals, rates = [], [], [], []
    group_vals = [[] for _ in GROUPS]
    for r in rows[::-1]:
        nm = ALIAS.get(r["model"], r["model"])
        if mark_repro and "复算" in str(r.get("rubric", "")):
            nm += " †"
        names.append(nm)
        d = dim_pairs(r)
        gv = []
        for _, keys, _c in GROUPS:
            got = sum(d[k][0] for k in keys if k in d)
            cap = sum(d[k][1] for k in keys if k in d) or sum(len([1]) for k in keys)
            gv.append(got if sum(d[k][0] for k in keys if k in d) else 0)
        #: 条长必须等于总分：分维按总分等比缩放（缺维/多维也一致）
        tot = int(r.get("total") or 0)
        have = sum(gv)
        if have > 0 and have != tot:
            scale = tot / have
            gv = [v * scale for v in gv]
            gv = [int(round(v)) for v in gv]
            diff = tot - sum(gv)
            gv[0] = max(0, gv[0] + diff)
        for gi, v in enumerate(gv):
            group_vals[gi].append(v)
        colors.append(color_for(r)); totals.append(tot)
        rates.append(r.get("rate", 0))
    y = np.arange(len(rows))
    left = np.zeros(len(rows))
    for gi, (label, _keys, col) in enumerate(GROUPS):
        vals = np.array(group_vals[gi], dtype=float)
        axb.barh(y, vals, left=left, color=col, height=0.72, label=label)
        left = left + vals
    from matplotlib.patches import Patch
    axb.legend(handles=[Patch(color=c, label=l) for l, _k, c in GROUPS],
               fontsize=6.6, frameon=False, ncol=1, loc="lower right")
    for i, (tot, rate) in enumerate(zip(totals, rates)):
        axb.text(tot + 6, i, f"{tot}  ({rate:.0f}%)", va="center", fontsize=8, color="#222")
    axb.set_yticks(y)
    axb.set_yticklabels(names, fontsize=y_fs)
    for lbl, c in zip(axb.get_yticklabels(), colors):
        lbl.set_color(c)
    axb.set_xlim(0, 700)
    axb.set_ylim(-0.7, n - 0.3)
    axb.set_title(title, fontsize=t_fs, loc="left")
    axb.set_xlabel("610 items", fontsize=8)
    axb.grid(axis="x", alpha=0.25); axb.set_axisbelow(True)
    for sp in ("top", "right"):
        axb.spines[sp].set_visible(False)

    data = np.full((n, len(dims)), np.nan)
    for j, (k, cn, den) in enumerate(dims):
        for i, r in enumerate(rows[::-1]):
            d = dim_pairs(r)
            if k in d:
                data[i, j] = d[k][0] / max(1, d[k][1])
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#f5f5f5")
    im = axh.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1, origin="lower")  # origin=lower: 与左栏 barh 的 y 顺序一致
    axh.set_xticks(range(len(dims)))
    axh.set_xticklabels([f"{cn}\n/{den}" for k, cn, den in dims], fontsize=8)
    axh.set_yticks([])
    axh.set_xticks(np.arange(-0.5, len(dims), 1), minor=True)
    axh.set_yticks(np.arange(-0.5, n, 1), minor=True)
    axh.grid(which="minor", color="white", linewidth=0.8)
    axh.tick_params(which="minor", length=0)
    for i, r in enumerate(rows[::-1]):
        for j, (k, cn, den) in enumerate(dims):
            d = dim_pairs(r)
            if k in d:
                axh.text(j, i, str(d[k][0]), ha="center", va="center", fontsize=6.5,
                         color="#222" if data[i, j] < 0.55 else "white")
    cb = fig.colorbar(im, ax=axh, fraction=0.018, pad=0.012)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("维度通过率", fontsize=7)
    if footer is None:
        footer = ("bars (5 groups): knowledge+domain (blue) · safety+halluc+fmt (orange) · "
                  "reasoning+tool+code (green) · eq+creative (purple) · english+translation (red) · "
                  "name colour: red = ours · purple = external · blank row = no per-dim answer sheet · "
                  "score = scope A (semantic + fact gate) · per-dim cells = semantic only · "
                  "code = execution judge · † = reproduced rubric")
    if footer:
        fig.text(0.005, 0.002, footer, fontsize=6.4 if compact else 6.8, color="#666")
    fig.subplots_adjust(left=0.17 if compact else 0.13, right=0.955 if compact else 0.93,
                        top=0.94 if compact else 0.95,
                        bottom=0.05 if not footer else (0.085 if compact else 0.05))
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("saved", out.name)


if __name__ == "__main__":
    raise SystemExit(main())
