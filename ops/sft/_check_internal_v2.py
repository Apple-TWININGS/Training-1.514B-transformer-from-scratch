# -*- coding: utf-8 -*-
"""核查新生成的 internal_v2 问答：金额残留 / 长度 / 与旧 internal 的去重 / 抽样。"""
import json
import pathlib
import re
from collections import Counter

NEW = pathlib.Path("D:/_work/sft_out/sft_internal_v2.jsonl")
OLD = pathlib.Path("docs/sft/buckets_final4/sft_internal_qa.jsonl")
REP = pathlib.Path("D:/_work/sft_out/report.md")

AMT = re.compile(r"\d[\d,，．.]*(?:\.\d+)?\s*(?:万元|元|块)|考核|罚款|扣款|扣罚|处罚|"
                 r"津贴|奖励|补贴|奖金|招标控制价|合同估算价")

rows = [json.loads(l) for l in NEW.read_text(encoding="utf-8").splitlines() if l.strip()]
old = [json.loads(l) for l in OLD.read_text(encoding="utf-8").splitlines() if l.strip()]
L = [len(r["answer"]) for r in rows]

out = []
out.append("# internal_v2 问答生成核查\n")
out.append("## 规模\n")
out.append("| 项 | 值 |\n|---|---|")
out.append("| 新生成 | **%d 条** |" % len(rows))
out.append("| 旧 internal | %d 条 |" % len(old))
out.append("| 答案长度 | 中位 %d · 最小 %d · 最大 %d 字 |"
           % (sorted(L)[len(L) // 2], min(L), max(L)))
qL = [len(r["prompt"]) for r in rows]
out.append("| 问句长度 | 中位 %d 字 |" % sorted(qL)[len(qL) // 2])

#: 金额残留
bad = [r for r in rows if AMT.search(r["answer"])]
out.append("| **金额残留** | **%d 条**（%.1f%%） |" % (len(bad), 100 * len(bad) / max(1, len(rows))))

#: 与旧 internal 去重（13-gram Jaccard）
def grams(s, n=13):
    s = "".join(ch for ch in s if not ch.isspace())
    return {s[i:i + n] for i in range(len(s) - n + 1)}

oldg = [grams(r["prompt"] + r["answer"]) for r in old]
dup = 0
for r in rows:
    g = grams(r["prompt"] + r["answer"])
    if not g:
        continue
    for og in oldg:
        u = len(g | og)
        if u and len(g & og) / u >= 0.5:
            dup += 1
            break
out.append("| **与旧 internal 重复**（Jaccard≥0.5） | **%d 条**（%.1f%%） |"
           % (dup, 100 * dup / max(1, len(rows))))

#: 按来源文件统计
by_src = Counter(r.get("src_file", "?")[:34] for r in rows)
out.append("\n## 产出最多的来源（前 12）\n")
out.append("| 文件 | 条数 |\n|---|---:|")
for k, v in by_src.most_common(12):
    out.append("| %s | %d |" % (k, v))

out.append("\n## 抽样 10 条\n")
for r in rows[:10]:
    out.append("**Q**：%s\n" % r["prompt"].replace("\n", " ").strip())
    out.append("**A**：%s\n" % r["answer"][:400])
    out.append("`src=%s  len=%d`\n" % (r.get("src_file", "?")[:40], len(r["answer"])))

if bad:
    out.append("\n## 金额残留样例（前 3）\n")
    for r in bad[:3]:
        m = AMT.search(r["answer"])
        out.append("- `%s` … 命中「%s」" % (r["prompt"][:50].replace("\n", " "), m.group(0)))

REP.write_text("\n".join(out), encoding="utf-8")
print("报告写出", REP)
