#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""复核 `sft_notes*` 里还剩哪些可疑题面，并列出样例供人工判断。"""
from __future__ import annotations

import json
import pathlib
import re

D = pathlib.Path("docs/sft/buckets_final4")
PATS = {
    "角色标签": r"导师|我的作答|学员|助手",
    "纯编号题面": r"讲讲[「\[]?\s*\d+\s*[.、]?\s*[」\]]?$",
    "带序号题面": r"讲讲[「\[]?\s*\d+\s*[.、]",
    "夜神月": r"夜神月",
    "空/极短题面": r"讲讲[「\[]?\s*[」\]]?$|讲讲[「\[]?.{0,2}[」\]]?$",
}


def main() -> int:
    for name in ("sft_notes", "sft_notes_html", "sft_notes_bili"):
        p = D / f"{name}.jsonl"
        if not p.is_file():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"== {name}: {len(rows):,} 条")
        for k, pat in PATS.items():
            hit = [r for r in rows if re.search(pat, str(r.get("prompt") or ""))]
            print(f"   {k}: {len(hit)}")
            for r in hit[:2]:
                print(f"      {str(r['prompt']).replace(chr(10), ' ')[:64]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
