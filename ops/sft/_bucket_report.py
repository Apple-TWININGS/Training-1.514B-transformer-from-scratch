#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SFT 桶总账：每个桶多少条、多少字、折多少 token、建议怎么混。

为什么要这张表
-------------
桶越拆越多（persona/code/debug/notes/tool/creative/life_kb/home/recipe/kb_facts/
kb_baike/kb_med/kb_psy/notes_bili/notes_html/cont_persona），混训前必须先看清
**每一桶占总 token 的比例**，否则又会回到「code 占 41%」那种偏科。

token 估算：中文约 1.6 字/token（65k 词表实测口径），下面按 `字数 / 1.6` 粗算。
"""
from __future__ import annotations

import json
import pathlib

D = pathlib.Path("docs/sft/buckets")
OUT = D / "_buckets_total.md"

#: 建议的训练占比（按 token），None = 不进 SFT
SUGGEST = {
    "sft_notes_html": ("知识打底", 0.18),
    "sft_notes_bili": ("知识打底", 0.02),
    "sft_kb_baike": ("知识打底", 0.12),
    "sft_kb_facts": ("知识打底", 0.10),
    "sft_kb_med": ("领域知识", 0.02),
    "sft_kb_psy": ("领域知识", 0.02),
    "sft_recipe": ("生活", 0.01),
    "sft_life_kb_gen": ("生活/地域", 0.06),
    "sft_persona": ("语气锚点", 0.08),
    "sft_persona_home": ("世界观", 0.01),
    "sft_creative": ("语气锚点", 0.04),
    "sft_code": ("能力", 0.20),
    "sft_debug": ("能力", 0.08),
    "sft_tool": ("格式", 0.06),
    "cont_persona": ("**不进 SFT**（mid/decay 长文）", None),
}


def main() -> int:
    rows = []
    for p in sorted(D.glob("*.jsonl")):
        n = chars = 0
        #: 按 "\n" 切而不是 splitlines()：`sft_kb_baike` 里有 2 个裸 U+2029
        #: （段落分隔符，在 JSON 字符串里合法），splitlines() 会把 2 行切成 4 段，
        #: 于是 15,000 条被数成 14,999 条（2026-10-31 核账时实测）。
        for line in p.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            chars += len(r.get("answer") or "")
        rows.append({"name": p.stem, "n": n, "chars": chars,
                     "tok": int(chars / 1.6)})

    tot = sum(r["tok"] for r in rows)
    sft = sum(r["tok"] for r in rows if SUGGEST.get(r["name"], ("", None))[1] is not None)
    lines = ["# SFT 桶总账（2026-10-31）", "",
             f"共 **{len(rows)}** 个桶 · {sum(r['n'] for r in rows):,} 条 · "
             f"{sum(r['chars'] for r in rows):,} 字 ≈ **{tot / 1e6:.2f}M token**", "",
             f"其中进 SFT 的约 **{sft / 1e6:.2f}M token**", "",
             "| 桶 | 条数 | 字数 | ≈token | 建议占比 | 现状占比 |", "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: -x["tok"]):
        role, sug = SUGGEST.get(r["name"], ("?", None))
        sug_s = "—" if sug is None else f"{sug:.0%}"
        lines.append(f"| `{r['name']}` | {r['n']:,} | {r['chars']:,} | {r['tok']:,} | "
                     f"{sug_s} | {r['tok'] / max(tot, 1):.1%} |")
    lines += ["", "## 读法", "",
              "* **现状占比**是「把现有桶全倒进一个文件」的结果 —— 上一版正是这么错的（code 41%）；",
              "* **建议占比**是分阶段混训时的目标，靠**重复采样**实现，不是靠丢数据；",
              "* `cont_persona` 是续写类，只给 mid/decay 期当长文数据，不进 SFT。"]
    OUT.write_text("\n".join(lines), encoding="utf-8")

    print(f"{len(rows)} 桶 · {sum(r['n'] for r in rows):,} 条 ≈ {tot / 1e6:.2f}M token")
    for r in sorted(rows, key=lambda x: -x["tok"])[:12]:
        print(f"  {r['name']:<22}{r['n']:>7,} 条  {r['tok'] / 1e6:>6.2f}M tok  "
              f"现占 {r['tok'] / max(tot, 1):>5.1%}")
    print(f"  报告 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
