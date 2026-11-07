# -*- coding: utf-8 -*-
"""SFT 重复处理 v2：**限量**而不是删到只剩 1 条。

v1 的错误（_dedup_answers.py）：
  对 law_qa 把「同一答案」删到只剩 1 条，删了 11,673 条。
  但诊断发现「同答案服务多个不同问法」是合法的（如 kb_facts 的
  北朝跨 140 年 × 3 种问法 = 263 个不同 prompt 共享一个答案）。
  直接删到 1 会把「问法鲁棒性」一起删掉。

v2 做法：
  · 每个相同答案**最多保留 N 条**（默认 5），超出才删
  · 完全重复的 (prompt, answer) 必删
  · 只处理 law_qa（kb_facts 经诊断属合法重复，不动）
  · 从 clean3 重建，不用已删过的 clean4
"""
import json
import pathlib
from collections import Counter, defaultdict

SRC = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean3.json")
OUT = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean5.json")
CAP = 5
TARGETS = ("law_qa",)

d = json.loads(SRC.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d
print("输入 %d 条（从 clean3 重建）" % len(it), flush=True)

by = defaultdict(list)
for x in it:
    by[x.get("tag", "?")].append(x)

kept, stats = [], Counter()
for tag, xs in by.items():
    if tag not in TARGETS:
        kept.extend(xs)
        continue
    seen_pair = set()
    ans_cnt = Counter()
    for x in xs:
        p, a = str(x.get("prompt", "")), str(x.get("answer", ""))
        if (p, a) in seen_pair:
            stats[tag + ":完全重复"] += 1
            continue
        seen_pair.add((p, a))
        ans_cnt[a] += 1
        if ans_cnt[a] > CAP:
            stats[tag + ":超上限%d" % CAP] += 1
            continue
        kept.append(x)
    print("  %-10s %6d -> %6d" % (tag, len(xs),
                                  len(xs) - stats[tag + ":完全重复"]
                                  - stats.get(tag + ":超上限%d" % CAP, 0)), flush=True)

print("\n删除明细：", dict(stats))
print("输出 %d 条（原 %d，删 %.2f%%）"
      % (len(kept), len(it), 100 * (len(it) - len(kept)) / len(it)))

OUT.write_text(json.dumps({"sft": kept}, ensure_ascii=False), encoding="utf-8")
c = Counter(str(x.get("answer", "")) for x in kept)
print("最高答案重复（应 ≤ %d）：%s" % (CAP, [(k[:30].replace("\n", " "), v)
                                             for k, v in c.most_common(3)]))
print("写出", OUT)
