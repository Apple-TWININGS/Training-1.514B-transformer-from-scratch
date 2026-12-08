# -*- coding: utf-8 -*-
"""把三张 610 榜合成 3 个文件：board610_all.{png,html,xlsx}。

三张榜：
  1) 规则榜（board610.json，v5.6+patch，0/1）
  2) 语义榜（board610_semantic.json，DeepSeek semantic；legacy 行标注）
  3) 当前视图（board610_gen.json，剔除 500M 历史臂）
"""
from __future__ import annotations
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "docs/bench"
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

SHORT = {"soup-chatfix-cs-7030": "融合0.7", "soup-chatfix-cs-6535": "融合0.65",
         "chatfix-mix-b100-lr2.5e-6": "聊天修复", "legal-boost-b100-lr1e-6": "法务补课",
         "safety-boost-b100-lr1e-6": "安全补课", "honest-fix-b100-lr1e-6": "诚实补课",
         "tool-fix-b100-lr1e-6": "工具补课", "clean-safe-mix-b100-lr2.5e-6": "清+安全",
         "Qwen3-32B (460/566)": "Qwen3-32B", "Qwen3-32B + OSS LoRA (574)": "Qwen3-32B+LoRA",
         "Qwen2.5-7B-LoRA（语义549）": "7B-LoRA", "Qwen2.5-7B-Instruct（语义541）": "7B-Instruct"}


def load_boards():
    rule = json.loads((BENCH / "board610.json").read_text(encoding="utf-8"))["rows"]
    sem = json.loads((BENCH / "board610_semantic.json").read_text(encoding="utf-8"))["rows"]
    M500 = {"ms", "ms5", "ms6", "ms7", "gen", "pro", "B500pro"}
    cur = [r for r in rule if str(r.get("model")) not in M500 and not r.get("base_type") == "外部底座-LoRA"]
    for rows in (rule, sem, cur):
        rows.sort(key=lambda r: -(r.get("total") or 0))
    return rule, sem, cur


def short(name: str) -> str:
    return SHORT.get(name, name if len(name) <= 22 else name[:21] + "…")


def build_png(rule, sem, cur):
    fig, axes = plt.subplots(1, 3, figsize=(20, 8.5))
    titles = ["规则榜（v5.6+patch, 0/1）", "语义榜（DeepSeek 语义重判）", "当前视图（剔除 500M/历史）"]
    for ax, rows, title in zip(axes, (rule, sem, cur), titles):
        top = rows[:18]
        names = [short(str(r.get("model"))) for r in top][::-1]
        vals = [(r.get("total") or 0) for r in top][::-1]
        colors = ["#c94f37" if r.get("ours") else "#6a3d9a" for r in top][::-1]
        ax.barh(names, vals, color=colors)
        for y, v in enumerate(vals):
            ax.text(v + 3, y, str(v), va="center", fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("610 / 610", fontsize=8)
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("610 榜（2026-12-09）· 红=自研 · 紫=外部", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = BENCH / "board610_all.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out.name)


def build_html(rule, sem, cur):
    def table(rows, cols):
        head = "".join(f"<th>{c}</th>" for c in cols)
        trs = []
        for i, r in enumerate(rows, 1):
            cells = [f"<td>{i}</td>", f"<td class='m'>{r.get('model')}</td>", f"<td>{r.get('total')}</td>"]
            tool = ((r.get("dims") or {}).get("agent") or [None])[0]
            cells.append(f"<td>{tool if tool is not None else '—'}</td>")
            cells.append(f"<td>{r.get('judge_id') or r.get('judge') or ''}</td>")
            cls = " class='ours'" if r.get("ours") else ""
            trs.append(f"<tr{cls}>" + "".join(cells) + "</tr>")
        return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(trs)}</tbody></table>"

    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>610 榜（2026-12-09）</title>
<style>body{{font-family:-apple-system,"Segoe UI","Noto Sans SC",sans-serif;margin:24px;color:#222}}
h1{{font-size:20px}} h2{{font-size:15px;margin-top:28px}}
table{{border-collapse:collapse;font-size:12px;margin:8px 0}}
th,td{{border:1px solid #ddd;padding:3px 6px;text-align:right}} th{{background:#f4f5f7}}
td.m{{text-align:left}} tr.ours td{{font-weight:650;color:#c94f37}}
.note{{color:#666;font-size:12px}}</style></head><body>
<h1>610 榜（2026-12-09）</h1>
<img src="board610_all.png" style="max-width:1400px;width:100%">
<p class="note">三张榜各自排序、不可混排；规则分=严格 0/1，语义分=DeepSeek 语义重判（legacy 行来自老 Agent 2026-11-26 验证）。</p>
<h2>① 规则榜（v5.6+patch）</h2>{table(rule, ["#","模型","610","工具/125","判据"])}
<h2>② 语义榜（DeepSeek semantic）</h2>{table(sem, ["#","模型","610","工具/125","判据"])}
<h2>③ 当前视图（剔除 500M / 历史臂）</h2>{table(cur, ["#","模型","610","工具/125","判据"])}
</body></html>"""
    out = BENCH / "board610_all.html"
    out.write_text(html, encoding="utf-8")
    print("saved", out.name)


def build_xlsx(rule, sem, cur):
    wb = Workbook()
    wb.remove(wb.active)
    for title, rows in (("规则榜", rule), ("语义榜", sem), ("当前视图", cur)):
        ws = wb.create_sheet(title)
        ws.append(["#", "模型", "610", "工具/125", "判据/来源"])
        for c in ws[1]:
            c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="F4F5F7")
        for i, r in enumerate(rows, 1):
            tool = ((r.get("dims") or {}).get("agent") or [None])[0]
            ws.append([i, r.get("model"), r.get("total"), tool if tool is not None else "", r.get("judge_id") or r.get("judge") or ""])
        ws.freeze_panes = "A2"
        for c in ws["B"]:
            c.alignment = Alignment(horizontal="left")
    out = BENCH / "board610_all.xlsx"
    wb.save(out)
    print("saved", out.name)


def main() -> int:
    rule, sem, cur = load_boards()
    build_png(rule, sem, cur)
    build_html(rule, sem, cur)
    build_xlsx(rule, sem, cur)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
