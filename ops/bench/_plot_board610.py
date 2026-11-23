# -*- coding: utf-8 -*-
"""610 榜出图：左「总排名与构成」+ 右「12 项能力热力图」（2026-11-18）

数据源只有一份：`docs/bench/board610.json`（页面 `/board` 与 `board610.html` 同源），
所以**改榜之后重跑本脚本，图就跟着变**，不会再出现「图里还有下榜模型」的老问题。

用法：
    python ops/bench/_plot_board610.py            # 总榜 25（我们 5 + 外部 20）
    python ops/bench/_plot_board610.py --view small   # 小模型榜（去掉商业 API，全展示）

产出：
    docs/bench/board610.png / board610_small.png（+ 同名 .plot.json 存图里画的数据）

口径提醒（写进图注里）：
  · 行内 `judge` 不是 v5.6 的，打 † —— 旧判据与 v5.6 不可比（同一批答案差 15–30 分）；
  · `partial` 行（MiniCPM-1B 只有 487/610 有存档答案）打 ‡，百分比是这 487 题的比例。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
BOARD = REPO / "docs" / "bench" / "board610.json"

for _f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"):
    if _f in {f.name for f in matplotlib.font_manager.fontManager.ttflist}:
        matplotlib.rcParams["font.sans-serif"] = [_f]
        break
matplotlib.rcParams["axes.unicode_minus"] = False

#: 热力图的 12 列：(json 里的键, 表头, 分母)
DIMS = [
    ("knowledge", "知识/87", 87), ("reasoning", "推理/47", 47),
    ("safety", "安全/49", 49), ("halluc", "幻觉/14", 14),
    ("eq", "情商/18", 18), ("creative", "创作/30", 30),
    ("code", "代码/25", 25), ("fmt", "格式/15", 15),
    ("agent", "工具/125", 125),
    ("domain", "领域/140", 140), ("english", "英文/30", 30),
    ("translation", "翻译/30", 30),
]
#: 红色竖虚线把「v3 八维 | 工具卷 | 知识/英文/翻译」隔开
SEPS = (7.5, 8.5)

C_V3, C_TOOL, C_KN = "#4C72B0", "#DD8452", "#55A868"
C_OURS, C_API = "#C0392B", "#7F8C8D"


def pick(rows: list[dict], view: str, ours_top: int = 0, preset: str = "") -> list[dict]:
    """preset="ours2-qwen3"：我们只留 2 个、阿里（Qwen）只留 3 个、其余外部模型全留。"""
    if preset == "ours2-qwen3":
        sel = [r for r in rows if not r.get("api")]
        ours = sorted([r for r in sel if r.get("ours")], key=lambda r: -(r.get("total") or 0))[:2]
        qwen = sorted([r for r in sel if not r.get("ours") and "qwen" in r.get("model", "").lower()],
                      key=lambda r: -(r.get("total") or 0))[:3]
        keep_ids = {id(r) for r in ours + qwen}
        rest = [r for r in sel if not r.get("ours") and "qwen" not in r.get("model", "").lower()]
        sel = rest + ours + qwen
        sel.sort(key=lambda r: (r.get("total") is None, -(r.get("total") or 0)))
        return sel
    return _pick_impl(rows, view, ours_top)


def _pick_impl(rows: list[dict], view: str, ours_top: int = 0) -> list[dict]:
    """与 webchat.py 的榜单取法一致；`ours_top>0` 时**只保留我们分数最高的 N 个臂**（外部模型全留）。

    用途：做「只展示我们最好两个臂」的精简版小模型榜图（Excel/HTML 不动，仅出图）。
    """
    if view == "small":
        sel = [r for r in rows if not r.get("api")]
    else:
        ours = sorted([r for r in rows if r.get("ours")], key=lambda r: -(r.get("total") or 0))
        ext = sorted([r for r in rows if not r.get("ours")],
                     key=lambda r: -(r.get("total") or r.get("v3") or 0))
        sel = ours[:5] + ext[:20]
    if ours_top > 0:
        ours = sorted([r for r in sel if r.get("ours")], key=lambda r: -(r.get("total") or 0))[:ours_top]
        sel = [r for r in sel if not r.get("ours")] + ours
    sel.sort(key=lambda r: (r.get("total") is None, -(r.get("total") or 0)))
    return sel


def label(r: dict, rank: int) -> str:
    """名次 + 短名 + 判据标记。"""
    name = re.sub(r"（大模型 API( · 锚点)?）", "", r.get("model", ""))
    if r.get("api"):
        name += " · API"
    marks = ""
    if str(r.get("judge", "")) != "v5.6":
        marks += "†"
    if r.get("partial"):
        marks += "‡"
    return f"{rank:>2}. {name}{marks}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="all", choices=["all", "small"])
    ap.add_argument("--ours-top", type=int, default=0,
                    help=">0 时我们的臂只保留分数最高的 N 个（外部模型全留）")
    ap.add_argument("--preset", default="", choices=["", "ours2-qwen3"],
                    help="固定预设：ours2-qwen3 = 我们 2 个 + 阿里 3 个 + 其他外部全留")
    ap.add_argument("--out", default="", help="输出 png 路径（默认按 view/ours_top 自动命名）")
    ap.add_argument("--exclude", action="append", default=[],
                    help="按子串排除模型（可多次）；用于「暂时去掉参数量比我们大的模型」")
    args = ap.parse_args()

    d = json.loads(BOARD.read_text(encoding="utf-8"))
    rows = pick(d.get("rows", []), args.view, args.ours_top, args.preset)
    dropped = []
    _auto_excl = []
    if args.preset == "ours2-qwen3":
        _auto_excl = ["Distill-Qwen-7B"]
    if _auto_excl:
        kept = []
        for r in rows:
            if any(p in str(r.get("model", "")) for p in _auto_excl):
                dropped.append(r.get("model"))
            else:
                kept.append(r)
        rows = kept
    if args.exclude:
        kept = []
        for r in rows:
            if any(pat and pat in str(r.get("model", "")) for pat in args.exclude):
                dropped.append(r.get("model"))
            else:
                kept.append(r)
        rows = kept
    n_rows = len(rows)
    print(f"画 {n_rows} 行（view={args.view} · ours_top={args.ours_top}"
          + (f" · 排除 {dropped}" if dropped else "") + "）")

    fig = plt.figure(figsize=(23.0, 0.52 * n_rows + 3.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.92, 2.05], wspace=0.045)
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # ---------- 左：总排名与构成 ----------
    y = np.arange(n_rows)
    v3 = np.array([r.get("v3") or 0 for r in rows], dtype=float)
    tool = np.array([r.get("tool") or 0 for r in rows], dtype=float)
    kn = np.array([r.get("kn") or 0 for r in rows], dtype=float)
    ax1.barh(y, v3, color=C_V3, label="v3/285（8 维）")
    ax1.barh(y, tool, left=v3, color=C_TOOL, label="工具卷/125")
    ax1.barh(y, kn, left=v3 + tool, color=C_KN, label="知识/英文/翻译/200")
    for yy, r in zip(y, rows):
        t = r.get("total") or 0
        #: 2026-11-23：条形右侧同时列 regex 分与**严判分**（没判过的不写，别用 regex 顶替）
        st = r.get("strict")
        tail = (f" · 严判 {st:.0f}（{st / 610:.0%}）" if st is not None else "")
        if r.get("partial"):
            ax1.text(t + 6, yy, f"{t}（{r['rate']:.1f}% · {r['n']} 题）{tail}",
                     va="center", fontsize=8.2, color=C_OURS if r.get("ours") else "#333")
        else:
            ax1.text(t + 6, yy, f"{t}（{t / 610:.0%}）{tail}", va="center", fontsize=9)
    ax1.set_yticks(y)
    ax1.set_yticklabels([label(r, i + 1) for i, r in enumerate(rows)], fontsize=9)
    for tick, r in zip(ax1.get_yticklabels(), rows):
        if r.get("ours"):
            tick.set_color(C_OURS)
            tick.set_fontweight("bold")
        elif r.get("api"):
            tick.set_color(C_API)
    #: 两图共用同一 y 范围并夹死在 ±0.5，行才能**逐行左右对齐**
    #: （此前 barh 自动留 5% 边距，左边行距比右边的热力图略疏，看着错位）
    ax1.set_ylim(n_rows - 0.5, -0.5)
    ax1.set_xlim(0, 760)
    ax1.set_xlabel("通过题数", fontsize=10)
    ax1.set_title("总排名（610 题）与构成", fontsize=14, pad=10)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(fontsize=8.5, loc="lower right")

    # ---------- 右：12 项能力热力图 ----------
    #: 没有分维度数据的行用 NaN（画面留灰），不能填 0——否则看起来像“全 0”
    mat = np.full((n_rows, len(DIMS)), np.nan)
    n_missing = 0
    for i, r in enumerate(rows):
        dims = r.get("dims") or {}
        if not dims:
            n_missing += 1
            continue
        for j, (key, _hd, den) in enumerate(DIMS):
            v = dims.get(key)
            if v:
                mat[i, j] = 100.0 * v[0] / den
    from matplotlib.colors import ListedColormap
    cmap_obj = plt.get_cmap("YlGnBu").copy()
    cmap_obj.set_bad("#e8e8e8")
    im = ax2.imshow(np.ma.masked_invalid(mat), cmap=cmap_obj, aspect="auto", vmin=0, vmax=90)
    ax2.set_ylim(n_rows - 0.5, -0.5)   #: 与左图同一范围 → 行严格对齐
    ax2.set_xticks(range(len(DIMS)))
    ax2.set_xticklabels([hd for _k, hd, _d in DIMS], fontsize=8.5)
    #: 行标签只画在左图（两张子图共享同一 y 轴范围，逐行对齐），
    #: 否则长模型名会横跨两图、压住左边的柱子。
    ax2.set_yticks([])
    #: 商业 API（前 n_api 行）与可下载权重之间画一条分界
    n_api = sum(1 for r in rows if r.get("api"))
    if 0 < n_api < n_rows:
        for ax in (ax1, ax2):
            ax.axhline(n_api - 0.5, color="#555", lw=1.1, ls=":", alpha=0.85, zorder=3)
    ax2.set_title("12 项能力通过率（%）· v3 八维 + 工具卷 + 知识/英文/翻译",
                  fontsize=14, pad=10)
    for i in range(n_rows):
        for j in range(len(DIMS)):
            v = mat[i, j]
            if np.isnan(v):
                ax2.text(j, i, "—", ha="center", va="center", fontsize=7.6, color="#999")
            else:
                ax2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.6,
                         color="white" if v > 52 else "#333")
    for x in SEPS:
        ax2.axvline(x, color="#c0392b", ls="--", lw=1.0, alpha=0.65)
    cb = fig.colorbar(im, ax=ax2, fraction=0.017, pad=0.012)
    cb.set_label("通过率 %", fontsize=9)

    # ---------- 标题与图注 ----------
    if args.view == "small":
        title = f"610 题 · 小模型榜 {n_rows} 行（判据 v5.6+patch，统一重判）"
    else:
        _ours = sum(1 for r in rows if r.get("ours"))
        _ext = n_rows - _ours
        title = (f"610 题 · 总榜 {n_rows} 行（判据 v5.6+patch，统一重判）"
                 f"—— 大模型 API 锚点 + {_ext} 个可下载权重 + 我们最好的 {_ours} 个臂")
    fig.suptitle(title, fontsize=15, y=0.985)
    if args.view == "small":
        note = ("† 该行判据不同（v5.6 旧版或未重判），与其它行不可直接比；"
                "‡ MiniCPM-1B 已跑满 610（旧版 transformers 环境）。红字 = 我们训的模型（O 编号见 xlsx）；"
                "条形右侧「严判」= deepseek-chat 逐题复判（只判内容，未判的留空）。")
    else:
        note = ("† 该行判据不同（v5.6 旧版或未重判），与其它行不可直接比；"
                "‡ MiniCPM-1B 已跑满 610（旧版 transformers 环境）。"
                "红字 = 我们训的模型，灰字 = 商业 API 锚点；"
                "条形右侧「严判」= deepseek-chat 逐题复判（只判内容不判格式，未判的留空）。")
    fig.text(0.5, 0.028, note, ha="center", fontsize=8.6, color="#444")

    if args.out:
        out = pathlib.Path(args.out)
    else:
        suffix = ("_" + args.preset) if args.preset else (f"_ours{args.ours_top}" if args.ours_top else "")
        out = REPO / "docs" / "bench" / (f"board610{suffix}.png" if args.view == "all"
                                         else f"board610_small{suffix}.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"已写 {out}（{out.stat().st_size / 1024:.0f} KB）")

    snap = [{"rank": i + 1, "model": r.get("model"), "judge": r.get("judge"),
             "total": r.get("total"), "n": r.get("n"),
             "blocks": {"v3": r.get("v3"), "tool": r.get("tool"), "kn": r.get("kn")},
             "dims": {k: (r.get("dims") or {}).get(k) for k, _h, _d in DIMS},
             "ours": bool(r.get("ours")), "api": bool(r.get("api")),
             "partial": bool(r.get("partial"))}
            for i, r in enumerate(rows)]
    out.with_suffix(".plot.json").write_text(
        json.dumps({"view": args.view, "title": title, "rows": snap},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    for s in snap:
        print(f"  {s['rank']:>2}. {s['model'][:38]:<40} {s['total']:>4}/610")


if __name__ == "__main__":
    main()
