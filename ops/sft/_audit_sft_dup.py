# -*- coding: utf-8 -*-
"""SFT 重复度审计：按 tag 统计唯一 prompt / 唯一 answer / 最高重复倍数。

背景：历史语料里 letter 类 2,112 条只有 88 个唯一答案（重复 24×），
这是会教模型背固定句式的坏数据。这里检查当前 SFT 有没有同类问题。
"""
import json
import pathlib
from collections import Counter, defaultdict

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean3.json")
OUT = pathlib.Path("/root/_sft_dup_audit.md")

d = json.loads(P.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d
print("总条数 %d" % len(it), flush=True)

by = defaultdict(list)
for x in it:
    by[x.get("tag", "?")].append(x)

rows = []
for tag, xs in by.items():
    n = len(xs)
    pc = Counter(str(x.get("prompt", "")) for x in xs)
    ac = Counter(str(x.get("answer", "")) for x in xs)
    amax = ac.most_common(1)[0][1] if ac else 0
    dup_ans = sum(1 for x in xs if ac[str(x.get("answer", ""))] > 1)
    rows.append((n, tag, len(pc), len(ac), amax, dup_ans))

rows.sort(reverse=True)
out = ["# 当前 SFT（pair_v9_clean3）重复度审计\n",
       "总 %d 条\n" % len(it),
       "## 按条数排序（前 30）\n",
       "| tag | 条数 | 唯一prompt | 唯一answer | 最高答案重复 | 答案重复的条目 |",
       "|---|---:|---:|---:|---:|---:|"]
for n, tag, up, ua, amax, da in rows[:30]:
    flag = " ⚠️" if amax >= 20 else ""
    out.append("| %s | %d | %d | %d | **%d×**%s | %d (%.0f%%) |"
               % (tag, n, up, ua, amax, flag, da, 100 * da / max(1, n)))

#: 最严重的 15 个（按最高重复倍数）
out.append("\n## 最高答案重复倍数（前 15）\n")
out.append("| tag | 条数 | 唯一answer | 最高重复 |\n|---|---:|---:|---:|")
for n, tag, up, ua, amax, da in sorted(rows, key=lambda r: -r[4])[:15]:
    out.append("| %s | %d | %d | **%d×** |" % (tag, n, ua, amax))

#: 全局：完全重复的 prompt+answer 对
pair = Counter((str(x.get("prompt", "")), str(x.get("answer", ""))) for x in it)
exact_dup = sum(v - 1 for v in pair.values() if v > 1)
out.append("\n## 全局\n")
out.append("- 完全重复的 (prompt, answer) 对：**%d 条冗余**（占 %.2f%%）"
           % (exact_dup, 100 * exact_dup / len(it)))
out.append("- 唯一 (prompt, answer) 对：%d / %d" % (len(pair), len(it)))

#: 抽 3 个最重复的答案看是什么
out.append("\n## 重复最多的 3 个答案\n")
for (p, a), c in pair.most_common(3):
    out.append("- **%d 次** · P：%s" % (c, p.replace("\n", " ")[:70]))
    out.append("  A：%s" % a.replace("\n", " ")[:120])

OUT.write_text("\n".join(out), encoding="utf-8")
print("最严重 tag（按最高重复）:", [(r[1], r[4]) for r in sorted(rows, key=lambda r: -r[4])[:5]])
print("完全重复冗余 %d 条 · 报告 %s" % (exact_dup, OUT))
