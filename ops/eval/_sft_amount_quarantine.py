# -*- coding: utf-8 -*-
"""SFT 金额类内部条款隔离清单。

用户 2026-11-07：
  「考核所在厂部人民币1000-3000元/次 我觉得这种别放吧
    一是可能变动 二是我不确定这种考核是不是合理」

分三档：
  A 必删：处罚/考核/罚款/扣款 + 具体金额（金额固化风险 + 合理性未确认）
  B 待定：提及考核/处罚但无金额（仍断言内部处罚做法）
  C 待议：津贴/奖励/补贴 + 金额、招投标金额门槛（会随制度变动，但性质不同）
"""
import json
import pathlib
import re
from collections import Counter

SFT = "/root/autodl-tmp/sft/pair_v9.json"
AMT = r"\d[\d,，．.]*(?:\.\d+)?\s*(?:—|-|~|至)?\s*\d*\s*(?:万元|元|块)"
PENALTY = re.compile(r"(考核|罚款|扣款|扣罚|处罚|惩处|追责|连带考核)")
REWARD = re.compile(r"(津贴|奖励|补贴|激励|奖金)")
THRESH = re.compile(r"(万元|元)(?:以上|以下|至)|合同估算价|控制价|预算")

A = re.compile(PENALTY.pattern + r"[^。；\n]{0,40}?" + AMT)
B = re.compile(PENALTY.pattern)
C1 = re.compile(REWARD.pattern + r"[^。；\n]{0,40}?" + AMT)
C2 = re.compile(THRESH.pattern)

d = json.loads(pathlib.Path(SFT).read_text(encoding="utf-8"))
items = d["sft"]
print("SFT 总条数 =", len(items), flush=True)

qa, qb, qc = [], [], []
for i, it in enumerate(items):
    txt = str(it.get("prompt", "")) + "\n" + str(it.get("answer", ""))
    tag = it.get("tag")
    if A.search(txt):
        qa.append((i, tag, txt))
    elif B.search(txt):
        qb.append((i, tag, txt))
    if C1.search(txt) or (C2.search(txt) and tag in ("internal", "tender", "tender_legacy")):
        qc.append((i, tag, txt))

def rep(name, rows):
    print("\n=== %s：%d 条 ===" % (name, len(rows)))
    print("  tag 分布：", dict(Counter(t for _, t, _ in rows).most_common(10)))

rep("A 必删（处罚类 + 金额）", qa)
rep("B 待定（提及处罚无金额）", qb)
rep("C 待议（津贴/奖励/招投标门槛）", qc)

print("\n--- A 档抽样 6 条 ---")
for i, tag, txt in qa[:6]:
    m = A.search(txt)
    print("-" * 70)
    print("#%d [%s] 命中：%s" % (i, tag, m.group(0)[:60] if m else ""))
    print("  " + txt[:200].replace("\n", " ⏎ "))

print("\n--- B 档抽样 3 条 ---")
for i, tag, txt in qb[:3]:
    print("-" * 70)
    print("#%d [%s]" % (i, tag))
    print("  " + txt[:180].replace("\n", " ⏎ "))

out = {"A_must_remove": [x[0] for x in qa],
       "B_review": [x[0] for x in qb],
       "C_review": [x[0] for x in qc],
       "counts": {"A": len(qa), "B": len(qb), "C": len(qc)}}
pathlib.Path("/root/_sft_amount_quarantine.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n汇总：", out["counts"])
print("清单写出 /root/_sft_amount_quarantine.json")
