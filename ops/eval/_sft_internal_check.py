# -*- coding: utf-8 -*-
"""重点核查：带「象屿 / OSS / 不锈钢 / 印尼」标识 + 审计词的条目，以及 internal / extractive_oss 两个 tag。"""
import json
import pathlib
import re
from collections import Counter

SFT = "/root/autodl-tmp/sft/pair_v9.json"
AUDIT = re.compile(r"审计发现|审计问题|审计意见|整改|内控缺陷|舞弊|违规|问责|通报批评|招投标|审计报告")
SENS = re.compile(r"象屿|OSS|不锈钢|印尼")

d = json.loads(pathlib.Path(SFT).read_text(encoding="utf-8"))
items = d["sft"]

hit = [i for i, it in enumerate(items)
       if SENS.search(str(it.get("prompt", "")) + str(it.get("answer", "")))
       and AUDIT.search(str(it.get("prompt", "")) + str(it.get("answer", "")))]
print("敏感标识 + 审计词 的条目：%d 条" % len(hit))
print("tag 分布：", dict(Counter(items[i].get("tag") for i in hit)))

print("\n===== 前 8 条全文抽样 =====")
for i in hit[:8]:
    it = items[i]
    print("-" * 72)
    print("#%d [%s]" % (i, it.get("tag")))
    print("  P: " + str(it.get("prompt"))[:260].replace("\n", " ⏎ "))
    print("  A: " + str(it.get("answer"))[:260].replace("\n", " ⏎ "))

for tag in ("internal", "extractive_oss"):
    sel = [it for it in items if it.get("tag") == tag]
    print("\n\n########## tag=%s 共 %d 条，抽样 4 条 ##########" % (tag, len(sel)))
    for it in sel[:4]:
        print("-" * 72)
        print("  P: " + str(it.get("prompt"))[:240].replace("\n", " ⏎ "))
        print("  A: " + str(it.get("answer"))[:240].replace("\n", " ⏎ "))
