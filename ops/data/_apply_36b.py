# -*- coding: utf-8 -*-
"""写入 36B 配额 + 补 BUCKETS（2026-11-15 00:50）"""
from __future__ import annotations

import json
import pathlib
import shutil

QUOTA = pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json")
TRAINER = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")

BY = {
    "zh_web": 2_870_000_000,
    "mnbvc_clean": 3_940_000_000,
    "wiki": 1_953_000_000,
    "ultrafine_zh": 900_000_000,
    "dl_wiki_zh": 500_000_000,
    "judgement_zh": 300_000_000,
    "stem_text": 30_000_000,
    "books_zh": 1_100_000_000,
    "novel": 600_000_000,
    "annual_report": 500_000_000,
    "zh_pro": 2_200_000_000,
    "en_edu": 5_000_000_000,
    "en_other": 700_000_000,
    "guten_books": 1_613_000_000,
    "parallel_zh_en": 1_465_000_000,
    "code": 4_640_000_000,
    "dl_code2": 2_000_000_000,
    "code_add": 1_800_000_000,
    "code_gold": 200_000_000,
    "math": 2_000_000_000,
    "cot_math": 300_000_000,
    "dialog": 805_000_000,
    "instr_seed": 275_000_000,
    "ind": 309_000_000,
}

total = sum(BY.values())
print(f"新配额 {len(BY)} 个桶 · {total/1e9:.3f}B · 步数 {round(total/24576):,}")

q = json.loads(QUOTA.read_text(encoding="utf-8"))
old = sum(q["by_bucket"].values())
q["by_bucket"] = BY
q["note_20261115_36b"] = ("36B 终版：代码 24%（含 dl_code2/code_add/code_gold）、英文 20.3%"
                          "（en_edu 5B + guten_books 全量）、对话+指令 3%、mnbvc 压到 3.94B")
shutil.copy2(QUOTA, QUOTA.with_name("v21_quota_ACTIVE.json.bak-31b"))
QUOTA.write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"配额已写：{old/1e9:.3f}B → {total/1e9:.3f}B（备份 .bak-31b）")

s = TRAINER.read_text(encoding="utf-8")
adds = []
if '"dl_code2"' not in s:
    anchor = '"code_add": ["code_add"],'
    if anchor in s:
        s = s.replace(anchor, anchor + '\n    "dl_code2": ["dl_code2"],', 1)
        adds.append("dl_code2")
    else:
        s = s.replace('"code_gold": ["code_gold"],',
                      '"code_gold": ["code_gold"],\n    "dl_code2": ["dl_code2"],', 1)
        adds.append("dl_code2")
if '"guten_books"' not in s:
    s = s.replace('"en_other": ["en_dedup"', '"guten_books": ["guten_books"],\n    "en_other": ["en_dedup"', 1) \
        if '"en_other": ["en_dedup"' in s else s
    if '"guten_books"' in s:
        adds.append("guten_books")
if '"instr_seed2"' not in s:
    s = s.replace('"instr_seed": ["instr_seed"]',
                  '"instr_seed": ["instr_seed", "instr_seed2"]', 1)
    adds.append("instr_seed2→instr_seed")
if adds:
    shutil.copy2(TRAINER, TRAINER.with_name(TRAINER.name + ".bak-36b"))
    TRAINER.write_text(s, encoding="utf-8")
    print("BUCKETS 已补：", ", ".join(adds))
else:
    print("BUCKETS 无需改动")
