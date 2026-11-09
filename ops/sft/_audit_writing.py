# -*- coding: utf-8 -*-
"""检查当前 SFT 有没有「写公文/信函/邮件/报告」这类写作能力。"""
import json
import pathlib
import re
from collections import Counter

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean5.json")
d = json.loads(P.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d

#: 写作类任务的典型问法
WRITE = re.compile(r"写一[封份个篇段则]|起草|帮我写|代写|拟一[份个]|拟写|"
                   r"公文|通知|请示|批复|报告|纪要|函|邮件|简历|总结|汇报|申请书|说明")
#: 具体文种
GENRES = {
    "邮件/信函": r"邮件|信函|书信|来函|复函|公函",
    "通知/公告": r"通知|公告|通告|通报",
    "请示/批复": r"请示|批复|报批",
    "报告/总结": r"工作报告|总结|汇报|述职|简报",
    "会议纪要": r"纪要|会议记录",
    "规章制度文本": r"制度|规定|办法|细则|流程文件",
    "简历/求职": r"简历|求职|自荐",
    "演讲稿/致辞": r"演讲|致辞|发言稿|讲话",
    "合同/协议": r"合同|协议|条款",
}

rows = [x for x in it if WRITE.search(str(x.get("prompt", "")))]
print("总 %d 条 · 疑似写作类 **%d 条（%.2f%%）**" % (len(it), len(rows), 100 * len(rows) / len(it)))
print("\n按 tag：", dict(Counter(x.get("tag") for x in rows).most_common(10)))

print("\n按文种：")
for name, pat in GENRES.items():
    n = sum(1 for x in rows if re.search(pat, str(x.get("prompt", ""))))
    print("  %-14s %5d 条  %s" % (name, n, "⚠️ 几乎没有" if n < 50 else ""))

print("\n=== 抽样 3 条写作类 ===")
for x in rows[:3]:
    print("-" * 66)
    print("  [%s] P: %s" % (x.get("tag"), str(x.get("prompt", "")).replace("\n", " ")[:130]))
    print("       A: %s" % str(x.get("answer", "")).replace("\n", " ")[:140])
