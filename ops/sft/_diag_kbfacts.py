# -*- coding: utf-8 -*-
"""诊断 kb_facts：为什么同一个答案重复 263 次（是生成 bug 还是合法同答）。"""
import json
import pathlib
from collections import Counter

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean4.json")
d = json.loads(P.read_text(encoding="utf-8"))
xs = [x for x in d["sft"] if x.get("tag") == "kb_facts"]
print("kb_facts %d 条" % len(xs))
c = Counter(str(x.get("answer", "")) for x in xs)
print("唯一答案 %d 个" % len(c))
top = c.most_common(3)
for a, n in top:
    same = [x for x in xs if str(x.get("answer", "")) == a]
    ups = set(str(x.get("prompt", "")) for x in same)
    print("\n答案「%s」出现 %d 次 · 涉及 %d 个不同 prompt" % (a[:50], n, len(ups)))
    for x in same[:5]:
        print("   P:", str(x.get("prompt", "")).replace("\n", " ")[:90])

#: 答案长度分布
L = sorted(len(str(x.get("answer", ""))) for x in xs)
print("\n答案长度：中位 %d · 最小 %d · 最大 %d"
      % (L[len(L) // 2], L[0], L[-1]))
tall = [x for x in xs if len(str(x.get("answer", ""))) > 60]
print("答案 >60 字的 %d 条（占 %.0f%%）" % (len(tall), 100 * len(tall) / len(xs)))
ct = Counter(str(x.get("answer", "")) for x in tall)
print("其中最高重复：", [(k[:30], v) for k, v in ct.most_common(3)] if ct else "无")
