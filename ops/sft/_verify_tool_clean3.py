# -*- coding: utf-8 -*-
"""核对 clean3：工具类（含新增四类）条数与能力维度覆盖。"""
import json
import pathlib
import re
from collections import Counter

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean3.json")
d = json.loads(P.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d

OLD = {"tool_seed", "tool_multi", "tool_hard", "tool_none", "tool_no_list",
       "tool_lookup_ce", "tool_note_add", "loop_call", "loop_final", "tool_call"}
NEW = {"tool_fail", "tool_parallel", "tool_clarify", "tool_chain"}
rows = [x for x in it if x.get("tag") in (OLD | NEW)]
print("总条数 %d" % len(it))
print("工具类合计 %d 条（%.3f%%）" % (len(rows), 100 * len(rows) / len(it)))
print("  旧 10 类 %d · 新增 4 类 %d"
      % (sum(1 for x in rows if x["tag"] in OLD),
         sum(1 for x in rows if x["tag"] in NEW)))
print("\n各 tag：")
for k, v in Counter(x["tag"] for x in rows).most_common():
    print("  %-16s %4d%s" % (k, v, "  ← 新增" if k in NEW else ""))

print("\n能力维度覆盖（在工具类内）：")
DIM = {
    "失败/异常处理": lambda p, a: x_tag in ("tool_fail",) or bool(
        re.search(r"error|失败|超时", p + a)),
    "并行调用": lambda p, a: "tool_calls" in a,
    "参数澄清/追问": lambda p, a: x_tag == "tool_clarify",
    "多步串联": lambda p, a: "已完成" in p or "下一步" in p,
}
for name, fn in DIM.items():
    n = 0
    for x in rows:
        x_tag = x["tag"]
        if fn(str(x.get("prompt", "")), str(x.get("answer", ""))):
            n += 1
    print("  %-16s %4d 条" % (name, n))
