# -*- coding: utf-8 -*-
"""盘点 SFT 里的工具调用数据：条数、格式、已用过的工具名。"""
import json
import pathlib
import re
from collections import Counter

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean2.json")
d = json.loads(P.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d

#: 疑似工具调用样本：prompt 里出现「可用工具」或「函数名」或 JSON 输出要求
TOOL = re.compile(r"可用工具|函数名|只输出.{0,6}JSON|\{\"tool\"|tool_call|工具调用")
hits = [x for x in it if TOOL.search(str(x.get("prompt", "")))]
print("疑似工具调用样本：%d 条" % len(hits))
print("按 tag：", dict(Counter(x.get("tag", "?") for x in hits).most_common(12)))

#: 抽工具名：形如 name(args)
FN = re.compile(r"\b([a-z_][a-z0-9_]{2,24})\(")
names = Counter()
for x in hits:
    for m in FN.finditer(str(x.get("prompt", ""))):
        names[m.group(1)] += 1
print("\n出现过的工具名（前 40）：")
for k, v in names.most_common(40):
    print("  %-22s %d" % (k, v))
print("\n不同工具名总数：%d" % len(names))

print("\n=== 抽样 4 条（看格式）===")
for x in hits[:4]:
    print("-" * 70)
    print("tag:", x.get("tag"))
    print("P:", str(x.get("prompt"))[:300].replace("\n", " ⏎ "))
    print("A:", str(x.get("answer"))[:200].replace("\n", " ⏎ "))
