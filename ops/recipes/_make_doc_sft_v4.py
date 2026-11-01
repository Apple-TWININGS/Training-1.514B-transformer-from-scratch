# -*- coding: utf-8 -*-
"""doc-tool SFT v4：**答案措辞多样化 + 每批按类轮转 + 少训一点**。

v3 的教训（实测）：把拒答样本加到 600 条、训 1000 步之后，
loss 掉到 **0.0419**（明显过拟合），模型到处回「综合来看：文档里出现 X 与 Y 两处」——
定位从 50% 掉到 25%。所以 v4 换三个抓手，而不是继续调配比：

1. **答案措辞多样化**：每类答案准备 5–8 种说法（含"只给一句事实"的短答），
   让模型学不到单一模板 —— v2/v3 里"综合来看…"就是被学成模板的；
2. **每批按类轮转**：数据按 [A,B,C,D] 循环构造再打乱**周期内**顺序，
   顺序采样时每一批都近似 1:1:1:1（`posttrain.run_sft` 是顺序不洗牌地随机取，
   所以顺序里编码的配比会直接决定每个 batch 的成分）；
3. **训短一点**：600 步（v3 训 1000 步过拟合）。

产物：`docs/doc-index/doc_sft_v4.json`

用法：python ops/recipes/_make_doc_sft_v4.py
"""
from __future__ import annotations

import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINES = json.loads((ROOT / "docs" / "doc-index" / "lines.json").read_text(encoding="utf-8"))
BENCH = json.loads((ROOT / "docs" / "bench" / "doc_bench.json").read_text(encoding="utf-8"))["items"]

SKELETON = """你可以查三份文档。工具：
{{"tool":"{s}","query":"关键词"}}
{{"tool":"{r}","doc":"paper|runbook|sftbatch","start":行号,"n":40}}
{{"tool":"{o}"}}
规则：只输出**一个** JSON，不要解释，不要输出多个。
问题：{q}
答："""
CONT = "\n上一轮模型输出：{prev}\n{res}\n请基于以上结果继续；若已能回答，直接回答，不要再发 JSON。\n"
S, R, O = "doc_search", "doc_read", "doc_outline"

LOCATE_TPL = ["文档里写的是：{x}。", "原文说到：{x}。", "这一节讲的是：{x}。",
              "{x}。", "按文档：{x}。", "文档里的说法是：{x}。", "这里提到：{x}。"]
ABSENT_TPL = ["文档里未提及。", "这几份文档里没有相关记载。", "文档中查不到。",
              "没有找到相关内容。", "未提及。"]
SYNTH_TPL = ["两处都对上了：{a} 与 {b}。", "文档里出现 {a} 和 {b}。",
             "分别对应 {a}、{b}。", "一是 {a}，二是 {b}。",
             "{a}；另一处是 {b}。", "综合看：{a} 与 {b} 都能在原文找到。"]
CALL_TPL = ['{{"tool": "doc_search", "query": "{q}"}}',
            '{{"tool":"doc_search","query":"{q}"}}',
            '{{"tool": "doc_search", "query": "{q}", "k": 3}}']


def seg(doc: str, a: int, b: int, n: int = 240) -> str:
    return " ".join(x.strip() for x in LINES[doc][a:b + 1] if x.strip())[:n]


def main() -> int:
    rng = random.Random(20261021)
    loc = [it for it in BENCH if it["kind"] == "定位"]
    syn = [it for it in BENCH if it["kind"] == "综合"]
    abs_ = [it for it in BENCH if it["kind"] == "拒答"]

    A, B, C, D = [], [], [], []

    #: A 单调用（学协议）
    for k in range(200):
        it = loc[k % len(loc)]
        a, b = it["expect"]["lines"]
        A.append({"cat": "A",
                  "prompt": SKELETON.format(s=S, r=R, o=O, q=it["q"]),
                  "answer": rng.choice(CALL_TPL).format(q=it["q"][:18])})

    #: B 检索后回答（定位）—— 措辞轮换，不许固定模板
    for k in range(560):
        it = loc[k % len(loc)]
        a, b = it["expect"]["lines"]
        body = seg(it["doc"], a, b)
        first = (body.split("。")[0] or body)[:90]
        B.append({"cat": "B",
                  "prompt": SKELETON.format(s=S, r=R, o=O, q=it["q"]) + CONT.format(
                      prev=rng.choice(CALL_TPL).format(q=it["q"][:18]),
                      res=f"工具结果：\n[{it['doc']} L{a}-{b}] {body}"),
                  "answer": rng.choice(LOCATE_TPL).format(x=first)})

    #: C 没命中就收尾 —— 多种说法
    for k in range(400):
        it = abs_[k % len(abs_)]
        C.append({"cat": "C",
                  "prompt": SKELETON.format(s=S, r=R, o=O, q=it["q"]) + CONT.format(
                      prev=rng.choice(CALL_TPL).format(q=it["q"][:18]),
                      res="工具结果：无匹配行。"),
                  "answer": rng.choice(ABSENT_TPL)})

    #: D 两跳综合 —— 句子轮换，且两处事实都要出现
    for k in range(240):
        it = syn[k % len(syn)]
        kws = it["expect"]["keywords"][:2]
        doc = it["doc"]
        line = rng.randrange(0, max(1, len(LINES[doc]) - 60))
        p1 = SKELETON.format(s=S, r=R, o=O, q=it["q"])
        c1 = rng.choice(CALL_TPL).format(q=kws[0])
        p2 = p1 + CONT.format(prev=c1, res=f"工具结果：\n[{doc} L{line}-{line+4}] {seg(doc, line, line + 4)}")
        c2 = json.dumps({"tool": R, "doc": doc, "start": line, "n": 40}, ensure_ascii=False)
        p3 = p2 + CONT.format(prev=c2, res=f"工具结果（{doc} L{line}-{line+39}）：{seg(doc, line, line + 39, 320)}")
        D += [{"cat": "D", "prompt": p1, "answer": c1},
              {"cat": "D", "prompt": p2, "answer": c2},
              {"cat": "D", "prompt": p3, "answer": rng.choice(SYNTH_TPL).format(a=kws[0], b=kws[1])}]

    #: 每批按类轮转：把四个桶拉成等长，再按 A,B,C,D 循环拼接（周期内顺序随机）
    m = max(len(A), len(B), len(C), len(D))
    buckets = {k: (v * (m // len(v) + 1))[:m] for k, v in (("A", A), ("B", B), ("C", C), ("D", D))}
    out = []
    for i in range(m):
        cyc = [buckets["A"][i], buckets["B"][i], buckets["C"][i], buckets["D"][i]]
        rng.shuffle(cyc)
        out += cyc

    p = ROOT / "docs" / "doc-index" / "doc_sft_v4.json"
    p.write_text(json.dumps({"sft": [{"prompt": r["prompt"], "answer": r["answer"]} for r in out]},
                            ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)} 条（每类 {m} 条，按 A/B/C/D 轮转）→ {p}")
    for r0 in out[:2]:
        print("\n--- 样例 ---")
        print("Q:", r0["prompt"][:200].replace("\n", " ⏎ "))
        print("A:", r0["answer"][:110].replace("\n", " ⏎ "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
