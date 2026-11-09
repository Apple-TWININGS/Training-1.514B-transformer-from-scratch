# -*- coding: utf-8 -*-
"""评估历史续写 SFT 能否并入：按 subject/source 分类，统计可用量与 persona 污染。"""
import json
import pathlib
import re
from collections import Counter

SRC = pathlib.Path(r"E:\模型权重备份\语料\sft-qa5-v7.json")
OUT = pathlib.Path("D:/_work/cont_eval.md")

d = json.loads(SRC.read_text(encoding="utf-8", errors="ignore"))
arr = d["sft"] if isinstance(d, dict) else d
print("总量 %d 条" % len(arr))

#: persona / 虚构角色标记（用户明确不进预训练的那套）
PERSONA = re.compile(r"陈深|首席科学家|推理工程师|机柜|小强|天桥|我说：|我叫")
#: 笔记体特征（碎片、无标点、列表）
NOTE = re.compile(r"^\s*[-•·\d]|、|；$")

sub = Counter(x.get("subject", "?") for x in arr)
src = Counter(str(x.get("source", "?")).replace("corpus:", "") for x in arr)
print("\nsubject：", dict(sub.most_common()))
print("\nsource 前 20：", dict(src.most_common(20)))

out = ["# 续写 SFT 可用性评估\n",
       "源：`%s` · %d 条\n" % (SRC.name, len(arr)),
       "## subject 分布\n", "| subject | 条数 |\n|---|---:|"]
for k, v in sub.most_common():
    out.append("| %s | %d |" % (k, v))

#: 按 subject 分组统计 persona 污染与长度
out.append("\n## 各 subject 的可用性\n")
out.append("| subject | 条数 | 含persona | 平均prompt长 | 平均answer长 | 样例 |\n|---|---:|---:|---:|---:|---|")
for k, _ in sub.most_common():
    sel = [x for x in arr if x.get("subject") == k]
    n = len(sel)
    npersona = sum(1 for x in sel if PERSONA.search(str(x.get("prompt", ""))))
    lp = sum(len(str(x.get("prompt", ""))) for x in sel) / max(1, n)
    la = sum(len(str(x.get("answer", ""))) for x in sel) / max(1, n)
    ex = str(sel[0].get("prompt", "")).replace("\n", " ")[:60] if sel else ""
    out.append("| %s | %d | %d (%.0f%%) | %.0f | %.0f | %s |"
               % (k, n, npersona, 100 * npersona / max(1, n), lp, la, ex))

#: story/letter 里去掉 persona 后还剩多少
clean_pool = [x for x in arr
              if x.get("subject") in ("story", "letter")
              and not PERSONA.search(str(x.get("prompt", "")))]
out.append("\n## 结论数字\n")
out.append("- `story + letter` 合计：%d 条"
           % sum(1 for x in arr if x.get("subject") in ("story", "letter")))
out.append("- 再加「不含 persona」过滤后：**%d 条**" % len(clean_pool))
out.append("- 若按「续写占总量 %.0f%%」并入，可并入上限约 %d 条"
           % (10.0, int(583743 * 0.10 / 0.90)))

#: 抽 3 条干净的 story/letter 样例
out.append("\n## 干净样例（不含 persona）\n")
for x in clean_pool[:3]:
    out.append("**subject=%s source=%s**" % (x.get("subject"), x.get("source")))
    out.append("- P：%s" % str(x.get("prompt", "")).replace("\n", " ")[:150])
    out.append("- A：%s\n" % str(x.get("answer", "")).replace("\n", " ")[:200])

OUT.write_text("\n".join(out), encoding="utf-8")
print("\n干净可用 %d 条 · 报告 %s" % (len(clean_pool), OUT))
