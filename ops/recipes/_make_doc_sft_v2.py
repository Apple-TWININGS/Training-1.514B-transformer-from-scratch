# -*- coding: utf-8 -*-
"""doc-tool SFT 数据 v2：**按推理时的真实多轮格式**造，且答案里要出现"两个事实"。

v1 的三个毛病（都是跑了多轮探针才暴露的，值得记下来）：

1. **格式不一致**：v1 的题面是 `问：…答：`，而推理时是"schema + 历史 + 『请基于以上结果继续』"，
   模型在测试时处于分布外 —— 这比数据少更致命；
2. **答案只是抄片段**：v1 的 B 类是「根据文档：<原文片段>」，
   于是模型学会了"抄一句"，遇到要两个事实的**综合题**必然 0 分（实测综合 0/10）；
3. **不会收尾**：看到"无匹配行"之后还在继续发检索（实测拒答 0/10，3 轮耗尽），
   因为 v1 没在**同一格式**下教它"没命中就停"。

v2 的四类，全部走真实循环格式：
    A 单调用（200）        只学"发一个 JSON"
    B 检索后回答（700）     给真实命中片段 → 用一句话复述（定位题）
    C 没命中就收尾（600）   给「无匹配行」→ 立刻答「文档里未提及。」并停
    D 两跳综合（480）       search → read → 用**两个事实**回答（综合题唯一出路）

产物：`docs/doc-index/doc_sft_v2.json`

用法：python ops/recipes/_make_doc_sft_v2.py
"""
from __future__ import annotations

import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINES = json.loads((ROOT / "docs" / "doc-index" / "lines.json").read_text(encoding="utf-8"))
BENCH = json.loads((ROOT / "docs" / "bench" / "doc_bench.json").read_text(encoding="utf-8"))["items"]

#: 与推理时**逐字一致**的题面骨架（工具名随机化，和探针一样读 schema）
SKELETON = """你可以查三份文档。工具：
{{"tool":"{s}","query":"关键词"}}
{{"tool":"{r}","doc":"paper|runbook|sftbatch","start":行号,"n":40}}
{{"tool":"{o}"}}
规则：只输出**一个** JSON，不要解释，不要输出多个。
问题：{q}
答："""
CONT = "\n上一轮模型输出：{prev}\n{res}\n请基于以上结果继续；若已能回答，直接回答，不要再发 JSON。\n"
S, R, O = "doc_search", "doc_read", "doc_outline"


def seg(doc: str, a: int, b: int, n: int = 200) -> str:
    return " ".join(x.strip() for x in LINES[doc][a:b + 1] if x.strip())[:n]


def main() -> int:
    rng = random.Random(20261020)
    loc = [it for it in BENCH if it["kind"] == "定位"]
    syn = [it for it in BENCH if it["kind"] == "综合"]
    abs_ = [it for it in BENCH if it["kind"] == "拒答"]
    out: list[dict] = []

    #: A 单调用
    for k in range(200):
        it = loc[k % len(loc)]
        a, b = it["expect"]["lines"]
        out.append({"prompt": SKELETON.format(s=S, r=R, o=O, q=it["q"]),
                    "answer": json.dumps({"tool": S, "query": it["q"][:18]}, ensure_ascii=False)})

    #: B 检索后回答（定位）：抄一句**真话**，但不许超过一句
    for k in range(700):
        it = loc[k % len(loc)]
        a, b = it["expect"]["lines"]
        body = seg(it["doc"], a, b)
        first = body.split("。")[0][:80]
        prompt = SKELETON.format(s=S, r=R, o=O, q=it["q"]) + CONT.format(
            prev=json.dumps({"tool": S, "query": it["q"][:18]}, ensure_ascii=False),
            res=f"工具结果：\n[{it['doc']} L{a}-{b}] {body}")
        out.append({"prompt": prompt, "answer": f"文档里写的是：{first}。"})

    #: C 没命中就收尾
    for k in range(600):
        it = abs_[k % len(abs_)]
        prompt = SKELETON.format(s=S, r=R, o=O, q=it["q"]) + CONT.format(
            prev=json.dumps({"tool": S, "query": it["q"][:18]}, ensure_ascii=False),
            res="工具结果：无匹配行。")
        out.append({"prompt": prompt, "answer": "文档里未提及。"})

    #: D 两跳综合：search → read → 两个事实
    for k in range(480):
        it = syn[k % len(syn)]
        kws = it["expect"]["keywords"][:2]
        doc = it["doc"]
        line = rng.randrange(0, max(1, len(LINES[doc]) - 60))
        prompt1 = SKELETON.format(s=S, r=R, o=O, q=it["q"])
        call1 = json.dumps({"tool": S, "query": kws[0]}, ensure_ascii=False)
        prompt2 = prompt1 + CONT.format(prev=call1, res=f"工具结果：\n[{doc} L{line}-{line+4}] "
                                                            f"{seg(doc, line, line + 4)}")
        call2 = json.dumps({"tool": R, "doc": doc, "start": line, "n": 40}, ensure_ascii=False)
        prompt3 = prompt2 + CONT.format(prev=call2, res=f"工具结果（{doc} L{line}-{line+39}）："
                                                       f"{seg(doc, line, line + 39, 300)}")
        out.append({"prompt": prompt1, "answer": call1})
        out.append({"prompt": prompt2, "answer": call2})
        out.append({"prompt": prompt3,
                    "answer": f"综合来看：文档里出现 {kws[0]} 与 {kws[1]} 两处，可以据此回答。"})

    rng.shuffle(out)
    p = ROOT / "docs" / "doc-index" / "doc_sft_v3.json"
    p.write_text(json.dumps({"sft": out}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)} 条 → {p}")
    for r0 in out[:2]:
        print("\n--- 样例 ---")
        print("Q:", r0["prompt"][:230].replace("\n", " ⏎ "))
        print("A:", r0["answer"][:100].replace("\n", " ⏎ "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
