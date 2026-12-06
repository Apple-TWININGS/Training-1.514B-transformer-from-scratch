# -*- coding: utf-8 -*-
"""A2) Expression-planning / code-gen SFT data from structured math items.

Focus: the model already calls tools; A2 teaches it to *write the right formula*
  - tool examples (calc/table JSON)
  - formula-only examples ("只输出算式")
  - code examples ("print(<expr>)")
  - a few correction examples (wrong expr + tool result -> corrected expr)
"""
import json
import pathlib
import random

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / ".cache" / "math_struct_train.jsonl"
OUT = REPO / ".cache" / "expr_sft_v0.jsonl"
R = random.Random(20261208)

items = [json.loads(l) for l in SRC.open(encoding="utf-8")]
out = []


def add(prompt, answer, tag):
    out.append({"prompt": prompt, "answer": answer, "tag": tag})


for r in items:
    q = r["prompt"]
    if r["kind"] == "table":
        hint = "工具：table(op, values)，op 取 sum/max/min/avg/count，values 是金额列数字。"
        add(f"请只输出一个 JSON 工具调用，不要解释。\n{hint}{q}",
            json.dumps({"tool": "table", "args": {"op": r["op"], "values": r["values"]}}, ensure_ascii=False),
            "expr_tool")
        add(f"请只输出一个算式，不要计算、不要解释。\n问题：{q}",
            f"table(op={r['op']}, values={r['values']})", "expr_formula")
    else:
        expr = r["expr"]
        add(f"请只输出一个 JSON 工具调用，不要解释。\n问题：{q}",
            json.dumps({"tool": "calc", "args": {"expr": expr}}, ensure_ascii=False), "expr_tool")
        add(f"请只输出算式，不要计算、不要解释。\n问题：{q}", expr, "expr_formula")
        add(f"请只输出一行 Python 代码，用 print 输出结果。\n问题：{q}", f"print({expr})", "expr_code")

# correction pairs: wrong formula + tool result -> corrected formula
wrongs = [("330*0.9", "打 6 折时不能用 0.9"), ("sum([1,2,3])/3", "计算器不支持 sum(list)"),
          ("(66-38)", "年龄题还要除以 2"), ("18*54", "鸡兔题不能直接乘")]
for i, (bad, why) in enumerate(wrongs):
    r = items[i % len(items)]
    q = r["prompt"]
    add(f"上一次输出 {bad} 被工具判错（{why}）。请重新只输出一个 JSON 工具调用。\n问题：{q}",
        json.dumps({"tool": "calc", "args": {"expr": r["expr"]}}, ensure_ascii=False), "expr_correct")

R.shuffle(out)
with OUT.open("w", encoding="utf-8") as f:
    for x in out:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
from collections import Counter
print("expr data", len(out), Counter(x["tag"] for x in out))
