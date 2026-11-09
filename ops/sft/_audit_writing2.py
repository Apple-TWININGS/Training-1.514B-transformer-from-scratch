# -*- coding: utf-8 -*-
"""收紧口径：只统计「要求模型产出文书」的样本（起草/撰写类任务）。

上一版把「提到通知/报告的」都算进去了（17.4%），是误判。
本版要求 prompt 里出现**起草动词**，且答案不是法条/解释体。
"""
import json
import pathlib
import re
from collections import Counter

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean5.json")
d = json.loads(P.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d

#: 起草动词必须出现在问句里
DRAFT = re.compile(r"(写|起草|拟|撰写|代写|帮忙写|给出).{0,8}"
                   r"(邮件|信|函|通知|公告|通报|请示|批复|报告|总结|汇报|纪要|"
                   r"简历|演讲稿|致辞|发言稿|申请书|说明|方案|公告)")
#: 答案里的法条/解释体特征（用于排除问答型）
LAWY = re.compile(r"依据第|根据《|第[一二三四五六七八九十百]+条|综上所述|该制度|本制度")

rows = [x for x in it if DRAFT.search(str(x.get("prompt", "")))]
real = [x for x in rows if not LAWY.search(str(x.get("answer", ""))[:200])]
print("总 %d 条" % len(it))
print("命中起草动词 **%d 条（%.2f%%）**" % (len(rows), 100 * len(rows) / len(it)))
print("其中答案不像法条解释的 **%d 条（%.2f%%）**" % (len(real), 100 * len(real) / len(it)))
print("\n按 tag：", dict(Counter(x.get("tag") for x in real).most_common(12)))

GENRES = {"邮件/信函": r"邮件|信函|来信|复函|公函",
          "通知/公告": r"通知|公告|通告|通报",
          "请示/批复": r"请示|批复", "报告/总结": r"报告|总结|汇报|述职",
          "会议纪要": r"纪要", "简历": r"简历|求职",
          "演讲稿": r"演讲|致辞|发言稿", "申请书/说明": r"申请书|说明"}
print("\n按文种（收紧后）：")
for name, pat in GENRES.items():
    n = sum(1 for x in real if re.search(pat, str(x.get("prompt", ""))))
    print("  %-12s %4d 条  %s" % (name, n, "⚠️ 几乎没有" if n < 100 else ""))

print("\n=== 抽样 5 条真·起草任务 ===")
for x in real[:5]:
    print("-" * 66)
    print("  [%s] P: %s" % (x.get("tag"), str(x.get("prompt", "")).replace("\n", " ")[:120]))
    print("       A: %s" % str(x.get("answer", "")).replace("\n", " ")[:120])
