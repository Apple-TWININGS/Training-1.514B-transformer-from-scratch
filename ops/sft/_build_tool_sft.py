# -*- coding: utf-8 -*-
"""A) tool-execution SFT data: prompt -> calc/table JSON call."""
import json
import random
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / ".cache" / "math_struct_train.jsonl"
OUT = REPO / ".cache" / "tool_sft_v0.jsonl"
R = random.Random(20261206)

rows = [json.loads(l) for l in SRC.open(encoding="utf-8")]


def table_hint(r):
    return "工具：table(op, values)，op 取 sum/max/min/avg/count，values 是金额列数字。"


out = []
for r in rows:
    if r["kind"] == "table":
        prompt = f"请只输出一个 JSON 工具调用，不要解释。\n{table_hint(r)}\n问题：{r['prompt']}"
        ans = json.dumps({"tool": "table", "args": {"op": r["op"], "values": r["values"]}},
                         ensure_ascii=False)
    else:
        prompt = f"请只输出一个 JSON 工具调用，不要解释。\n问题：{r['prompt']}"
        ans = json.dumps({"tool": "calc", "args": {"expr": r["expr"]}}, ensure_ascii=False)
    out.append({"prompt": prompt, "answer": ans, "tag": "hard_tool"})

# a few "compute then answer" examples so the model doesn't forget final answers
for r in rows[:150]:
    if r["kind"] != "table":
        out.append({"prompt": r["prompt"] + "只输出数字。", "answer": r["ans"], "tag": "hard_tool_direct"})

R.shuffle(out)
with OUT.open("w", encoding="utf-8") as f:
    for x in out:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
print("tool data", len(out))
