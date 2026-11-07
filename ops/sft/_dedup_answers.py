# -*- coding: utf-8 -*-
"""SFT 答案级去重：去掉「同一答案重复多次」的冗余条目。

判据：
  · 按 (answer) 分组；(prompt, answer) 完全相同的必去重
  · 同一 answer 对应多个不同 prompt 时，**只在 answer 较长（>60 字）时**才去重
    —— 短答案（"是"/"不能同时主张"）本来就会合法地服务多个问题
  · 保留每组第一条
只处理有问题的 tag：kb_facts / law_qa（审计发现最高重复 263× / 47×）
"""
import json
import pathlib
from collections import Counter, defaultdict

SRC = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean3.json")
OUT = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean4.json")
TARGETS = ("kb_facts", "law_qa")
MIN_LEN = 60

d = json.loads(SRC.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d
print("输入 %d 条" % len(it), flush=True)

#: 先按 tag 分组
by = defaultdict(list)
for x in it:
    by[x.get("tag", "?")].append(x)

kept, removed = [], Counter()
for tag, xs in by.items():
    if tag not in TARGETS:
        kept.extend(xs)
        continue
    seen_pair = set()
    seen_ans = set()
    n0 = len(xs)
    for x in xs:
        p, a = str(x.get("prompt", "")), str(x.get("answer", ""))
        key = (p, a)
        if key in seen_pair:
            removed[tag + ":完全重复"] += 1
            continue
        seen_pair.add(key)
        if len(a) > MIN_LEN:
            if a in seen_ans:
                removed[tag + ":同答案"] += 1
                continue
            seen_ans.add(a)
        kept.append(x)
    print("  %-12s %6d -> %6d（删 %d）" % (tag, n0, n0 - sum(
        v for k, v in removed.items() if k.startswith(tag)), sum(
        v for k, v in removed.items() if k.startswith(tag))), flush=True)

print("\n删除明细：", dict(removed))
print("输出 %d 条（原 %d，删 %.2f%%）"
      % (len(kept), len(it), 100 * (len(it) - len(kept)) / len(it)))

OUT.write_text(json.dumps({"sft": kept}, ensure_ascii=False), encoding="utf-8")

#: 复核
c = Counter(str(x.get("answer", "")) for x in kept)
worst = c.most_common(3)
print("\n去重后最高答案重复：", [(w[:40].replace("\n", " "), n) for w, n in worst])
print("写出", OUT)
