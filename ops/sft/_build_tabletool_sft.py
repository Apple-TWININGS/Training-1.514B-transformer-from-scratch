# -*- coding: utf-8 -*-
"""Build table-tool SFT data: prompt -> {"tool":"table", ...}, no direct table answers.

Varied headers/formats, all ops, plus error-recovery examples.
"""
import json
import pathlib
import random

OUT = pathlib.Path(__file__).resolve().parents[2] / ".cache" / "tabletool_sft_v0.jsonl"
R = random.Random(20261211)
rows = []
seen = set()


def add(prompt, ans):
    key = (prompt, ans)
    if key in seen:
        return
    seen.add(key)
    rows.append({"prompt": prompt, "answer": ans, "tag": "table_tool"})


def table_block(vals, variant):
    k = len(vals)
    if variant == 0:
        header = "项目,金额"
        labels = [f"项目{i+1}" for i in range(k)]
    elif variant == 1:
        header = "A,B"
        labels = [f"X{i+1}" for i in range(k)]
    elif variant == 2:
        header = "商品,金额"
        labels = [f"商品{i+1}" for i in range(k)]
    else:
        header = "部门,预算"
        labels = [f"部门{i+1}" for i in range(k)]
    body = "\n".join(f"{labels[i]},{vals[i]}" for i in range(k))
    return header + "\n" + body


def question(op, variant):
    col = "金额" if variant in (0, 2) else ("B" if variant == 1 else "预算")
    if op == "sum":
        return f"求 {col} 列的总和。只输出 JSON 工具调用。"
    if op == "max":
        return f"求 {col} 列的最大值。只输出 JSON 工具调用。"
    if op == "min":
        return f"求 {col} 列的最小值。只输出 JSON 工具调用。"
    if op == "avg":
        return f"求 {col} 列的平均值。只输出 JSON 工具调用。"
    return f"求 {col} 列中大于 100 的数值个数。只输出 JSON 工具调用。"


for i in range(2000):
    k = R.randint(3, 8)
    vals = [R.randint(10, 400) for _ in range(k)]
    op = R.choice(["sum", "max", "min", "avg", "count"])
    if op == "avg":
        vals[-1] += (-sum(vals)) % k
    variant = R.randrange(4)
    table = table_block(vals, variant)
    hint = "工具：table(op, values)，op 取 sum/max/min/avg/count，values 是金额列数字。"
    prompt = (f"请只输出一个 JSON 工具调用，不要解释。\n{hint}\n{table}\n\n"
              f"{question(op, variant)}")
    ans = json.dumps({"tool": "table", "args": {"op": op, "values": vals}}, ensure_ascii=False)
    add(prompt, ans)

# error recovery examples
for i in range(200):
    k = R.randint(3, 6)
    vals = [R.randint(10, 300) for _ in range(k)]
    op = R.choice(["sum", "max", "min", "avg", "count"])
    if op == "avg":
        vals[-1] += (-sum(vals)) % k
    variant = R.randrange(4)
    table = table_block(vals, variant)
    prompt = (f"上一次工具调用失败：values 里混入了非数字或 op 不合法。请重新只输出一个合法 JSON 工具调用。\n"
              f"工具：table(op, values)，op 取 sum/max/min/avg/count，values 是金额列数字。\n{table}\n\n"
              f"{question(op, variant)}")
    ans = json.dumps({"tool": "table", "args": {"op": op, "values": vals}}, ensure_ascii=False)
    add(prompt, ans)

R.shuffle(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as f:
    for x in rows:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
print("tabletool rows", len(rows), "->", OUT)
