# -*- coding: utf-8 -*-
"""抽出历史语料里的 agent / letter / length 三类，看格式能否直接并入。

背景（_eval_cont_merge 的发现）：
  · note 219,939（94%）是碎片笔记体，平均 23 字，不能用
  · story 9,850 里 59% 含 persona，且是「请接着往下写」形态
  · **letter 2,112 + length 2,304 是「问：… 答：」指令形态、0% persona** ← 可能是真可用的
  · 另有 corpus:agent 约 700 条，需看格式
"""
import json
import pathlib
import re
from collections import Counter

SRC = pathlib.Path(r"E:\模型权重备份\语料\sft-qa5-v7.json")
OUT = pathlib.Path("D:/_work/hist_extract_usable.md")

d = json.loads(SRC.read_text(encoding="utf-8", errors="ignore"))
arr = d["sft"] if isinstance(d, dict) else d
print("总 %d" % len(arr))


def dump(name, sel, n=5):
    out = ["\n## %s（%d 条）\n" % (name, len(sel))]
    if not sel:
        out.append("（无）")
        return out
    ln_p = sum(len(str(x.get("prompt", ""))) for x in sel) / len(sel)
    ln_a = sum(len(str(x.get("answer", ""))) for x in sel) / len(sel)
    out.append("- prompt 均长 %.0f 字 · answer 均长 %.0f 字" % (ln_p, ln_a))
    for x in sel[:n]:
        out.append("\n**source=%s subject=%s**" % (x.get("source"), x.get("subject")))
        out.append("- P：%s" % str(x.get("prompt", "")).replace("\n", " ⏎ ")[:200])
        out.append("- A：%s" % str(x.get("answer", "")).replace("\n", " ⏎ ")[:240])
    return out


agent = [x for x in arr if "agent" in str(x.get("source", "")).lower()]
letter = [x for x in arr if x.get("subject") == "letter"]
length = [x for x in arr if x.get("subject") == "length"]
#: 指令形态判定：prompt 里出现「问：」或「答：」
instr = lambda xs: sum(1 for x in xs if re.search(r"问：|答：", str(x.get("prompt", ""))))

out = ["# 历史语料里可能可用的三类\n",
       "| 类 | 条数 | 指令形态 | 占比 |\n|---|---:|---:|---:|"]
for name, xs in (("agent", agent), ("letter", letter), ("length", length)):
    k = instr(xs)
    out.append("| %s | %d | %d | %.0f%% |" % (name, len(xs), k, 100 * k / max(1, len(xs))))
out += dump("agent", agent, 6)
out += dump("letter", letter, 4)
out += dump("length", length, 4)

#: agent 里有没有工具调用 JSON
js = [x for x in agent if re.search(r'\{"tool"|tool_calls|\btool\b', str(x.get("answer", "")))]
out.append("\n## agent 里含工具调用 JSON 的：%d / %d\n" % (len(js), len(agent)))

OUT.write_text("\n".join(out), encoding="utf-8")
print("agent=%d letter=%d length=%d · 含toolJSON=%d · 报告 %s"
      % (len(agent), len(letter), len(length), len(js), OUT))
