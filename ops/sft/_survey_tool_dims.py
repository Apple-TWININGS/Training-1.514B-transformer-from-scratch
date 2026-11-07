# -*- coding: utf-8 -*-
"""工具调用能力的精确盘点：各格式条数 + 场景覆盖（多步/失败恢复/并行/无工具）。"""
import json
import pathlib
import re
from collections import Counter

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean2.json")
d = json.loads(P.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d

TOOLTAGS = ("tool_seed", "tool_multi", "tool_hard", "tool_none", "tool_no_list",
            "tool_lookup_ce", "tool_note_add", "loop_call", "loop_final",
            "tool_call", "tool_use")
rows = [x for x in it if x.get("tag") in TOOLTAGS]
print("工具类标签合计 %d 条（占 SFT %.3f%%）" % (len(rows), 100 * len(rows) / len(it)))
print("\n各 tag：")
for k, v in Counter(x["tag"] for x in rows).most_common():
    print("  %-18s %4d" % (k, v))

#: 能力维度覆盖
DIM = {
    "单次调用": lambda p, a: bool(re.search(r'\{"tool"', a)),
    "多步串联": lambda p, a: "已完成" in p or "下一步" in p,
    "最终回答（收尾）": lambda p, a: not re.search(r'\{"tool"', a) and "已完成" in p,
    "无需工具": lambda p, a: "不需要" in a or "无法" in a or "没有合适的工具" in a,
    "多工具选择": lambda p, a: str(p).count("；") >= 2,
    "失败/异常处理": lambda p, a: bool(re.search(r"失败|错误|error|报错|重试", p + a)),
    "并行调用": lambda p, a: "同时" in p or "并行" in p,
    "参数澄清/追问": lambda p, a: bool(re.search(r"缺少|未提供|请问|需要确认", a)),
}
print("\n能力维度覆盖：")
for name, fn in DIM.items():
    n = sum(1 for x in rows if fn(str(x.get("prompt", "")), str(x.get("answer", ""))))
    print("  %-18s %4d 条  %s" % (name, n, "⚠️ 偏少" if n < 60 else ""))

print("\n=== 各 tag 的工具名抽样（看场景）===")
FN = re.compile(r"\b([a-z_][a-z0-9_]{2,24})\(")
for t in ("tool_seed", "tool_multi", "tool_hard", "tool_none", "loop_call"):
    sel = [x for x in rows if x["tag"] == t][:40]
    ns = Counter()
    for x in sel:
        for m in FN.finditer(str(x.get("prompt", ""))):
            ns[m.group(1)] += 1
    print("  %-12s %s" % (t, ", ".join(k for k, _ in ns.most_common(8))))
