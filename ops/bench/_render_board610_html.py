#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""由 board610.json 渲染 docs/bench/board610.html（2026-11-17）

之前 HTML 是手写死的，JSON 更新了页面也不变。这里做成生成器：
数据唯一来源 = `docs/bench/board610.json`，页面只是它的视图。
"""
from __future__ import annotations

import html
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
JSON = ROOT / "docs/bench/board610.json"
OUT_ALL = ROOT / "docs/bench/board610.html"
OUT_SMALL = ROOT / "docs/bench/board610_small.html"
OUT = OUT_ALL

DIMS = [
    ("知识/87", "knowledge", 87), ("推理/47", "reasoning", 47),
    ("安全/49", "safety", 49), ("幻觉/14", "halluc", 14),
    ("情商/18", "eq", 18), ("创作/30", "creative", 30),
    ("代码/25", "code", 25), ("格式/15", "fmt", 15),
    ("supp·领域/140", "domain", 140),
    ("英文/30", "english", 30), ("翻译/30", "translation", 30),
]

CSS = """
:root{--bg:#0b0e12;--panel:#141a21;--line:#222a34;--txt:#e6eaf0;--dim:#8d98a8;--acc:#67e8c3}
body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.55 -apple-system,"Segoe UI",system-ui,sans-serif;padding:22px}
h1{font-size:20px;margin:0 0 4px} .sub{color:var(--dim);font-size:13px;margin-bottom:14px}
table{border-collapse:collapse;width:100%;background:var(--panel)}
th,td{border:1px solid var(--line);padding:7px 9px;text-align:center;white-space:nowrap}
th{background:#10161d;color:#9fb0c3;font-weight:600}
td.m{text-align:left;font-weight:600} td.p{color:var(--dim)} td.tot{font-weight:700;color:var(--acc)}
td.st{font-weight:700;color:#e8c67f}
tr.ours{background:#10251c} tr:hover{background:#182430}
.note{color:var(--dim);font-size:12px;margin-top:10px}
.badge{display:inline-block;margin-left:6px;padding:0 5px;border-radius:4px;
  background:#3a2e10;color:#e8c67f;font-size:11px;font-weight:500}
.badge.anchor{background:#2a1f3a;color:#c9a6ff}
.badge.legacy{background:#2b2b2b;color:#9aa4b2}
"""


def _pick_top25(rows: list[dict]) -> list[dict]:
    """我们最强 5 个 + 外部 15 个，合起来按分数排。"""
    ours = [r for r in rows if r.get("ours")]
    ext = [r for r in rows if not r.get("ours")]
    ours.sort(key=lambda r: -(r.get("total") or 0))
    ext.sort(key=lambda r: -(r.get("total") or (r.get("v3") or 0)))
    picked = ours[:5] + ext[:20]
    picked.sort(key=lambda r: (r.get("total") is None, -(r.get("total") or 0)))
    return picked

def main() -> int:
    import sys as _sys
    _small = "--small" in _sys.argv
    data = json.loads(JSON.read_text(encoding="utf-8"))
    #: 2026-11-17 用户要求：**按分数统一排名**（flash 第一可以）。
    #: 判据差异用角标标出来（v5 无名角标 / 旧判据 / 锚点 / 50% 基座），不再分组。
    global OUT
    if _small:
        OUT = OUT_SMALL
        rows = sorted([r for r in data["rows"] if not r.get("api")],
                      key=lambda r: (r.get("total") is None, -(r.get("total") or 0)))
    else:
        rows = _pick_top25(data["rows"])

    head = ["#", "模型", "参数", "总/610", "通过率", "严判/610", "严判率", "工具卷/125"]
    head += [name for name, _, _ in DIMS]
    th = "".join(f"<th>{h}</th>" for h in head)

    body = []
    for i, r in enumerate(rows, 1):
        #: 2026-11-17：绿底（ours）**只认 JSON 里的 `ours` 字段**。
        #: 之前用「名字里含 1.5B」判断，把外部的 `Qwen2.5-1.5B-Instruct` 也标成了我们的。
        ours = bool(r.get("ours"))
        cls = " class='ours'" if ours else ""
        note = r.get("note") or ""
        badge = f"<span class='badge'>50%</span>" if "50%" in note else ""
        rank = str(i)
        if r.get("anchor"):
            badge += "<span class='badge anchor'>大模型 API</span>"
        elif not str(r.get("judge", "")).startswith("v5"):
            badge += "<span class='badge legacy'>旧判据</span>"
        #: 2026-11-23：严判分（Flash 统一裁判，内容口径）。没判过就显示「—」，不拿 regex 冒充。
        st_v = r.get("strict")
        st_r = r.get("strict_rate")
        cells = [
            f"<td>{rank}</td>",
            f"<td class='m'>{html.escape(r['model'])}{badge}</td>",
            f"<td class='p'>{r.get('params', '')}</td>",
            f"<td class='tot'>{r['total'] if r.get('total') is not None else '—'}</td>",
            f"<td>{(str(r['rate'])+'%') if r.get('rate') is not None else 'v3-only'}</td>",
            f"<td class='st'>{f'{st_v:.0f}' if st_v is not None else '—'}</td>",
            f"<td>{f'{st_r:.1f}%' if st_r is not None else '—'}</td>",
            f"<td>{r.get('tool', '')}</td>",
        ]
        dims = r.get("dims") or {}
        for _, key, den in DIMS:
            got = (dims.get(key) or [0, den])[0]
            cells.append(f"<td>{got}/{den}</td>")
        body.append(f"<tr{cls}>" + "".join(cells) + "</tr>")

    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>610 题 · {("小模型榜" if _small else "总榜")}</title>
<style>{CSS}</style></head><body>
<h1>{html.escape(data.get("title_all" if not _small else "title_small", "610 题"))}</h1>
<div class="sub">{html.escape(data.get("sub_small" if _small else "sub_all", "610 = v3 285 + 工具 125 + supp 200"))}</div>
<table><tr>{th}</tr>{''.join(body)}</table>
<div class="note" style="margin-top:10px;line-height:1.7">卷别说明：<b>v3</b> 285 = 知识87·推理47·安全49·幻觉14·情商18·创作30·代码25·格式15 ｜ <b>tool</b> 125 = 工具调用（选择/参数/多步编排/不该调用/危险拒绝/结果解读/消歧）｜ <b>supp</b> 200 = supplementary 补充卷 = <b>领域140·英文30·翻译30</b>（supp 里**没有** knowledge 题；knowledge 只在 v3 的 87 题里）｜ trick 20 = 常识陷阱，单独报分不计入 610</div>
<div class="note" style="margin-top:6px;line-height:1.7"><b>两把尺子</b>：<b>总/610</b> 是 regex 判据 v5.6（可复现、每题键在卷里）；<b>严判/610</b> 是同一批答卷交给 deepseek-chat 逐题重判（batch 10、温度 0、答案键 1123 版、<b>只判内容不判格式</b>，v=1/0.5/0）。两列不可互比：对头部 API 两列几乎同分，对我方自训臂 regex 高估 6–13 分。「—」= 没判过，不用 regex 顶替。</div>
<div class="note">{html.escape(data.get('note', ''))}</div>
<h2 style="margin-top:22px">图上读数</h2>
<img src="board610.png" alt="610 总榜（统一判据重判）" style="max-width:100%;border-radius:8px">
<div class="note" style="margin-top:8px">固定格式：去掉商业 API；我们保留最好的 2 个臂、阿里（Qwen）保留 3 个，其余外部可下载模型全留。</div>
</body></html>
"""
    OUT.write_text(page, encoding="utf-8")
    print(f"✅ {OUT} · {len(rows)} 行 · {OUT.stat().st_size/1024:.1f} KB")
    for i, r in enumerate(rows[:8], 1):
        print(f"  {i:>2} {r['model'][:38]:<38}{r['total']:>5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
