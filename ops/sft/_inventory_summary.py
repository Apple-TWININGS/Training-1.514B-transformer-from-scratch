#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把第二轮盘点结果按「数据集」归并，出一张能直接据以决策的账。

归并规则：按 `out/` 前缀、按顶层目录名分组；同组的文件条数相加（**注意**：
`sft-qa5-*` 都是**同一批数据在不同臂上的混合版**，不能相加，只取最大的/最新的那一份，
这里明确标出来，避免把 25 个 60 MB 合成 1500 万条重复样本）。
"""
from __future__ import annotations

import json
import pathlib
from collections import defaultdict

SRC = pathlib.Path("docs/sft/_inventory2.json")
OUT = pathlib.Path("docs/sft/_inventory_summary.md")


def group_of(rel: str) -> str:
    rel = rel.replace("\\", "/")   # Windows 的 relative_to 给反斜杠，上一版因此分组全散了
    if rel.startswith("out/sft-qa5-"):
        return "out/ 各臂混合包（同一批数据，多臂版本，不可相加）"
    if rel.startswith("out/"):
        return "out/ 其它产出"
    if rel.startswith("history/"):
        return "history/（会话记录，不是 SFT 数据）"
    top = rel.split("/")[0]
    return top


def main() -> int:
    rows = json.loads(SRC.read_text(encoding="utf-8"))
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[group_of(r["rel"])].append(r)

    lines = ["# SFT 资产账（2026-10-30 盘点）", "",
             "来源：仓库 `docs/`、`小模型语料/`、`E:\\BaiduNetdiskDownload\\_SFT_20261027`。",
             "只统计 >200 KB 的文件（小样例/清单不算）。", ""]
    tot_mb = 0.0
    for g, items in sorted(groups.items(), key=lambda kv: -sum(i["mb"] for i in kv[1])):
        mb = sum(i["mb"] for i in items)
        n = sum(i["n"] for i in items)
        tot_mb += mb
        marker = "（**不可相加**，见下）" if g.startswith("out/ 各臂混合包") else ""
        lines += [f"## {g}{marker}", "", f"* 文件 {len(items)} 个 · 合计 **{mb:.1f} MB** · 条数合计 {n:,}", "",
                  "| 文件 | MB | 条数 | 类型 |", "|---|---|---|---|"]
        for it in sorted(items, key=lambda x: -x["mb"])[:12]:
            lines.append(f"| `{it['rel']}` | {it['mb']:.1f} | {it['n']:,} | {it['kind']} |")
        if len(items) > 12:
            lines.append(f"| …另外 {len(items) - 12} 个 | | | |")
        lines.append("")
    lines += [f"**总计 {tot_mb:.0f} MB**", ""]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {OUT}")
    for g, items in sorted(groups.items(), key=lambda kv: -sum(i["mb"] for i in kv[1])):
        print(f"  {sum(i['mb'] for i in items):>8.1f} MB  {len(items):>3} 文件  {g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
