# -*- coding: utf-8 -*-
"""合规扫描：SFT 语料里有没有「真实内部审计发现」。

规则（用户 2026-11-07 澄清）：
  ❌ 真实的内部审计发现 —— 如「采购招投标 XXX 应整改」这类具体问题/整改事项，不得进 SFT/RAG
  ✅ 审计技术、知识点、通用问答 —— 可以放

判据：一条样本同时出现「审计类词」与「具体指向词」（单位/部门/项目/金额）才算疑似真实发现；
只含审计方法/准则条文的算知识点，不报警。
"""
import json
import pathlib
import re
from collections import Counter

SFT = "/root/autodl-tmp/sft/pair_v9.json"
AUDIT = re.compile(r"审计发现|审计问题|审计意见|整改|内控缺陷|舞弊|违规|问责|通报批评|"
                   r"招投标|招标|投标|审计报告")
#: 具体指向：单位/部门/项目/金额，说明是"某次真实审计"
CONCRETE = re.compile(r"我司|我公司|本公司|集团公司|分公司|事业部|该单位|该部门|部门|车间|"
                      r"\d+\s*万|\d+\s*亿元|项目组|抽查|抽样发现|经查")
SENSITIVE = re.compile(r"象屿|OSS|不锈钢|印尼|冶炼")

d = json.loads(pathlib.Path(SFT).read_text(encoding="utf-8"))
items = d["sft"]
print("SFT 条数 =", len(items), flush=True)

cnt = Counter()
suspect = []
for i, it in enumerate(items):
    txt = str(it.get("prompt", "")) + "\n" + str(it.get("answer", ""))
    if not AUDIT.search(txt):
        continue
    cnt["含审计类词"] += 1
    cnt["tag:" + str(it.get("tag"))] += 1
    if CONCRETE.search(txt):
        cnt["且有具体指向"] += 1
        if SENSITIVE.search(txt):
            cnt["且含公司/项目标识"] += 1
        suspect.append((i, it.get("tag"), txt[:200]))

print("\n=== 计数 ===")
for k, v in cnt.most_common(20):
    print("  %-24s %d" % (k, v))

print("\n=== 疑似真实审计发现（同时有审计词 + 具体指向）前 12 条 ===")
for i, tag, txt in suspect[:12]:
    print("-" * 70)
    print("#%d [%s]" % (i, tag))
    print("  " + txt.replace("\n", " ⏎ ")[:260])

print("\n疑似总数 = %d / %d（%.3f%%）"
      % (len(suspect), len(items), 100 * len(suspect) / max(1, len(items))))
pathlib.Path("/root/_sft_audit_scan.json").write_text(
    json.dumps({"counts": dict(cnt), "suspect_idx": [x[0] for x in suspect],
                "suspect_tag": [x[1] for x in suspect]}, ensure_ascii=False, indent=1),
    encoding="utf-8")
