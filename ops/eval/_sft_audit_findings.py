# -*- coding: utf-8 -*-
"""决定性检查：SFT 里到底有没有「真实的审计发现 / 整改事项」。

规则禁止的是：如「采购招投标 XXX 应整改」这类**具体问题清单与整改要求**。
允许的是：审计技术、知识点、通用问答，以及公司管理制度本身（制度≠审计发现）。

判据用强词：审计发现 / 审计问题 / 问题清单 / 整改通知 / 整改事项 / 审计意见书 / 内控缺陷清单
"""
import json
import pathlib
import re
from collections import Counter

SFT = "/root/autodl-tmp/sft/pair_v9.json"
STRONG = re.compile(r"审计发现|审计问题|问题清单|整改通知|整改事项|审计意见书|"
                    r"内控缺陷清单|审计组|被审计|审计整改|违规问题")
d = json.loads(pathlib.Path(SFT).read_text(encoding="utf-8"))
items = d["sft"]

hit = []
for i, it in enumerate(items):
    txt = str(it.get("prompt", "")) + "\n" + str(it.get("answer", ""))
    if STRONG.search(txt):
        hit.append((i, it.get("tag"), txt))

print("强词命中：%d 条" % len(hit))
print("tag 分布：", dict(Counter(t for _, t, _ in hit)))

print("\n===== 全部命中抽样（最多 10 条）=====")
for i, tag, txt in hit[:10]:
    print("-" * 72)
    print("#%d [%s]" % (i, tag))
    print("  " + txt[:300].replace("\n", " ⏎ "))

#: 是否落在公司文档里（同时含公司标识）
SENS = re.compile(r"象屿|OSS|PTOSS|OBSIDIAN|不锈钢")
both = [(i, t, x) for i, t, x in hit if SENS.search(x)]
print("\n其中同时含公司标识的：%d 条" % len(both))
for i, tag, txt in both[:6]:
    print("-" * 72)
    print("#%d [%s]" % (i, tag))
    print("  " + txt[:300].replace("\n", " ⏎ "))

pathlib.Path("/root/_sft_audit_findings.json").write_text(
    json.dumps({"n_strong": len(hit), "n_with_company": len(both),
                "idx": [i for i, _, _ in hit], "tag": [t for _, t, _ in hit]},
               ensure_ascii=False, indent=1), encoding="utf-8")
