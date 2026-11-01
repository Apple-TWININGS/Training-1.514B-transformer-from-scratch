#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""删掉 SFT 里「答案太短」的样本（用户 2026-10-31：太短就删）。

为什么只删一部分桶
------------------
「短答案」在不同桶里含义完全不同：

| 桶 | 短答案是 |
|---|---|
| `sft_persona` / `sft_creative` / `sft_persona_home` | **故意的**（小模型语气锚点就是一两句） |
| `sft_kb_facts` | **故意的**（"公元前2070年" 这种表格型 QA） |
| `sft_tool` | **故意的**（一行 JSON） |
| `sft_notes*` / `sft_kb_baike` / `sft_kb_med` / `sft_kb_psy` / `sft_life_kb_gen` | 太短 = 没有信息量，学不到东西 |
| `sft_code` / `sft_debug` | 长短跟正确性无关，不动 |

所以按桶设阈值，产出 `docs/sft/buckets_final/`。

产物
----
    docs/sft/buckets_final/<同名>.jsonl
    docs/sft/_short_report.md
"""
from __future__ import annotations

import json
import pathlib

SRC = pathlib.Path("docs/sft/buckets_fixed")
OUT = pathlib.Path("docs/sft/buckets_final")
REPORT = pathlib.Path("docs/sft/_short_report.md")

#: 需要「答案至少多少字」的桶；不在表里的桶原样保留
MIN_CHARS = {
    "sft_notes": 30,
    "sft_notes_html": 60,
    "sft_notes_bili": 60,
    "sft_kb_baike": 30,
    "sft_kb_med": 60,
    "sft_kb_psy": 30,
    "sft_life_kb_gen": 30,
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(SRC.glob("*.jsonl")):
        limit = MIN_CHARS.get(p.stem, 0)
        kept, dropped = [], 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if limit and len(str(d.get("answer") or "").strip()) < limit:
                dropped += 1
                continue
            kept.append(d)
        with open(OUT / p.name, "w", encoding="utf-8") as f:
            for d in kept:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        rows.append((p.stem, limit, len(kept) + dropped, len(kept), dropped))
        flag = f"阈值 {limit} 字" if limit else "不动"
        print(f"  {p.stem:<22}{len(kept) + dropped:>7,} → {kept.__len__():>7,} "
              f"（{flag}，删 {dropped}）")

    lines = ["# 短答案清理（2026-10-31）", "",
             f"输入 `docs/sft/buckets_fixed/` → 输出 `docs/sft/buckets_final/`", "",
             "| 桶 | 阈值 | 原条数 | 保留 | 删除 |", "|---|---|---|---|---|"]
    for name, lim, n, k, d in rows:
        lines.append(f"| `{name}` | {lim if lim else '—'} | {n:,} | {k:,} | {d} |")
    total_before = sum(r[2] for r in rows)
    total_after = sum(r[3] for r in rows)
    lines += ["", f"总计 {total_before:,} → **{total_after:,}** 条"
              f"（删 {total_before - total_after:,}）", "",
              "> 人设/创作/工具/facts 的短答案是**故意的**，没有删；"
              "`sft_code`、`sft_debug` 长短与正确性无关，也没有动。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n总计 {total_before:,} → {total_after:,} 条 · 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
