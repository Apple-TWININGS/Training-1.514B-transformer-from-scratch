#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""修 `sft_notes*` 里那批「占位式题面」。

用户 2026-10-31 指出：`讲讲「第 1 组（5 题）」` 这种 prompt 是错的 —— 它来自 markdown 的分组标题，
不是知识点本身，模型学不到东西。

两类修法
--------
1. `sft_notes` 的「第 N 组（M 题）」：从**答案第一条加粗标题**里取知识点
   （`**1. 版本控制系统**` → `版本控制系统`），取不到就删掉这条；
2. `sft_notes_html` 的「八、二叉树（12 题）」：去掉中文序号前缀与「（N 题）」后缀 → `二叉树`。

产物：就地覆盖 `docs/sft/buckets_final4/sft_notes*.jsonl` + 报告。
"""
from __future__ import annotations

import json
import pathlib
import re

D = pathlib.Path("docs/sft/buckets_final4")
REPORT = pathlib.Path("docs/sft/_notes_prompt_fix.md")

GROUP = re.compile(r"第\s*\d+\s*组\s*[（(]\s*\d+\s*题\s*[)）]")
CN_NUM = re.compile(r"^[一二三四五六七八九十百]+\s*[、.．]\s*")
CNT = re.compile(r"[（(]\s*\d+\s*题\s*[)）]\s*$")
BOLD = re.compile(r"\*\*\s*(?:[0-9]+[.、)]\s*)?([^*]{2,30}?)\s*\*\*")


def main() -> int:
    stats = []
    for name in ("sft_notes", "sft_notes_html", "sft_notes_bili"):
        p = D / f"{name}.jsonl"
        if not p.is_file():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        kept, fixed, dropped = [], 0, 0
        for r in rows:
            q = str(r.get("prompt") or "")
            m = re.search(r"讲讲「(.+?)」", q)
            if not m:
                kept.append(r)
                continue
            title = m.group(1).strip()
            new_title = None
            if GROUP.search(title):
                b = BOLD.search(str(r.get("answer") or ""))
                if b:
                    new_title = b.group(1).strip()
                else:
                    dropped += 1
                    continue
            elif CN_NUM.match(title) or CNT.search(title):
                new_title = CNT.sub("", CN_NUM.sub("", title)).strip()
            if new_title and new_title != title and len(new_title) >= 2:
                r["prompt"] = q.replace(f"讲讲「{title}」", f"讲讲「{new_title}」")
                fixed += 1
            kept.append(r)
        with open(p, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats.append((name, len(rows), len(kept), fixed, dropped))
        print(f"  {name:<18}{len(rows):>6,} → {len(kept):>6,}（改题面 {fixed}，删 {dropped}）")

    lines = ["# notes 占位题面修复（2026-10-31）", "",
             "用户指出：`讲讲「第 1 组（5 题）」` 这类 prompt 不是知识点，学不到东西。", "",
             "| 桶 | 原条数 | 现条数 | 改题面 | 删（取不到知识点） |", "|---|---|---|---|---|"]
    for name, n0, n1, fx, dr in stats:
        lines.append(f"| `{name}` | {n0:,} | {n1:,} | {fx} | {dr} |")
    lines += ["", "## 修法", "",
              "1. `第 N 组（M 题）` → 从答案里第一条加粗标题取知识点（`**1. 版本控制系统**` → `版本控制系统`）；",
              "2. `八、二叉树（12 题）` → 去掉中文序号与「（N 题）」→ `二叉树`。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
