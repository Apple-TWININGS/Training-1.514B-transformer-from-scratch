# -*- coding: utf-8 -*-
"""v8.6 修正版（2026-11-22）：只删「印尼语 / OSS 公司制度 / 镍铁 / 象屿 / 印尼法规」，
**保留 GB 标准、财务金融、审计、关务、招投标、工程建设**等通用专业内容。
"""
from __future__ import annotations

import collections
import json
import pathlib
import re

SRC = pathlib.Path("/root/autodl-tmp/sft/v8_5b.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_6.jsonl")

#: 只删这 5 类
DROP_EXACT = {"nickel_smelting", "xiangyu", "id_regs", "company_policy", "ind_lang", "ind"}
DROP_SUB = ("nickel", "xiangyu", "id_regs", "company_policy", "ind_lang")
#: 印尼语特征词（印尼语正文，不是中文）
ID_WORDS = re.compile(r"\b(yang|dan|untuk|dengan|tidak|adalah|pada|dari|akan|saya|kita)\b", re.I)
CJK = re.compile(r"[\u4e00-\u9fff]")


def drop(tag: str, text: str) -> bool:
    t = (tag or "").lower()
    if t in DROP_EXACT or any(s in t for s in DROP_SUB):
        return True
    #: 印尼语正文：非中文占比高 且 命中印尼语常用词
    if len(CJK.findall(text)) < 0.25 * max(1, len(text)) and len(ID_WORDS.findall(text)) >= 3:
        return True
    return False


kept = []
before = collections.Counter()
after = collections.Counter()
n = 0
with SRC.open(encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        n += 1
        tag = str(r.get("tag") or "?")
        before[tag] += 1
        if drop(tag, str(r.get("prompt") or "") + " " + str(r.get("answer") or "")):
            continue
        kept.append(r)
        after[tag] += 1

removed = before - after
print(f"源 {n:,} → 保留 {len(kept):,}（删 {n-len(kept):,}，{1-len(kept)/n:.1%}）")
print("\n删掉的 tag（前 12）：")
for t, c in removed.most_common(12):
    print(f"  {t:<26}{c:>7,}")
print("\n保留的大 tag（前 12）：")
for t, c in after.most_common(12):
    print(f"  {t:<26}{c:>7,}")

L = sorted(len(str(r.get("answer") or "")) for r in kept)
toks = sum(len(str(r.get("prompt") or r.get("answer") or "")) for r in kept) / 1.6
steps = int(toks * 1.2 / (8 * 1024))
print(f"\n答案中位 {L[len(L)//2]} 字 · 估算 {toks/1e6:.0f}M token · 建议步数 {steps:,}")
OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept), encoding="utf-8")
print(f"→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")
