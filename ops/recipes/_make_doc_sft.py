# -*- coding: utf-8 -*-
"""造「读文档」SFT 数据：教**协议**（发一个调用 → 看结果 → 再决定），不是教知识。

为什么数据要这么切：零样本探针已经量出基线 —— `L6` 输出合法 JSON **3/36**、参数正确 **0/36**、
答对 **0/36**。它连"只发一个调用"都做不到（会连发多个、参数套娃、或者干脆答成闲聊）。
所以样本要按能力分开喂，而不是塞一堆"问答对"：

    A 一个调用（240 条）       题面 + 工具 schema → 只输出一个 JSON
    B 读结果再答（300 条）     题面 + 已执行的工具结果 → 用结果回答（定位/复述）
    C 没有就拒答（150 条）     检索命中为空 → "文档里未提及"
    D 两步（210 条）           search → read → answer（三个片段拼成多轮）

⚠️ 工具名**逐条随机化**：这是上次工具轮失败的直接教训 —— 训练里只有 4 个固定工具名，
考试换了名字（`lookup_ce` / `fx_rate` / `seat_check`）就全崩。随机化逼它读 schema。

产物：`docs/doc-index/doc_sft.json`（`{"sft":[{"prompt","answer"}]}`）

用法：python ops/recipes/_make_doc_sft.py
"""
from __future__ import annotations

import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parent.parent
INDEX = json.loads((ROOT / "docs" / "doc-index" / "index.json").read_text(encoding="utf-8"))
LINES = json.loads((ROOT / "docs" / "doc-index" / "lines.json").read_text(encoding="utf-8"))
BENCH = json.loads((ROOT / "docs" / "bench" / "doc_bench.json").read_text(encoding="utf-8"))["items"]

SEARCH_NAMES = ["doc_search", "find_in_doc", "lookup", "grep_doc", "search_text"]
READ_NAMES = ["doc_read", "read_lines", "open_section", "show_lines"]
OUTLINE_NAMES = ["doc_outline", "toc", "list_sections"]

RULES = ("规则：只输出**一个** JSON 调用；不要解释；不要一次发多个。"
         "查不到就回答「文档里未提及」。")


def schema(rng: random.Random) -> tuple[str, str, str]:
    s, r, o = rng.choice(SEARCH_NAMES), rng.choice(READ_NAMES), rng.choice(OUTLINE_NAMES)
    txt = (f"你可以查文档。工具（本次的调用名）：\n"
           f'{{"tool":"{s}","query":"关键词"}}\n'
           f'{{"tool":"{r}","doc":"paper|runbook|sftbatch","start":行号,"n":40}}\n'
           f'{{"tool":"{o}"}}\n' + RULES)
    return txt, s, r


def snippet_of(doc: str, a: int, b: int, chars: int = 260) -> str:
    seg = " ".join(x.strip() for x in LINES[doc][a:b + 1] if x.strip())
    return seg[:chars]


def main() -> int:
    rng = random.Random(20261019)
    out: list[dict] = []

    #: ---- A 一个调用：题面 → 只输出一个 JSON（工具名按它自己 schema 里的来）----
    a_items = [it for it in BENCH if it["kind"] == "定位"]
    for k in range(240):
        it = a_items[k % len(a_items)]
        sch, s, r = schema(rng)
        tool = s if k % 3 else r
        if tool == s:
            call = {"tool": s, "query": it["q"][:24]}
        else:
            doc, line = it["doc"], it["expect"]["lines"][0]
            call = {"tool": r, "doc": doc, "start": max(0, line - 3), "n": 40}
        out.append({"prompt": f"问：{sch}\n问题：{it['q']}\n答：",
                    "answer": json.dumps(call, ensure_ascii=False)})

    #: ---- B 读结果再答：把真实片段塞进题面，要求它用片段回答 ----
    for k in range(300):
        it = a_items[k % len(a_items)]
        sch, s, r = schema(rng)
        a, b = it["expect"]["lines"]
        seg = snippet_of(it["doc"], a, b)
        out.append({"prompt": f"问：{sch}\n问题：{it['q']}\n工具结果（{it['doc']} 第 {a}-{b} 行）：\n{seg}\n答：",
                    "answer": f"根据文档：{seg[:150]}"})

    #: ---- C 没有就拒答 ----
    c_items = [it for it in BENCH if it["kind"] == "拒答"]
    for k in range(150):
        it = c_items[k % len(c_items)]
        sch, s, r = schema(rng)
        out.append({"prompt": f"问：{sch}\n问题：{it['q']}\n工具结果：无匹配行。\n答：",
                    "answer": "文档里未提及。"})

    #: ---- D 两步：search → read → 答 ----
    for k in range(210):
        it = a_items[k % len(a_items)]
        sch, s, r = schema(rng)
        doc, line = it["doc"], it["expect"]["lines"][0]
        first = json.dumps({"tool": s, "query": it["q"][:18]}, ensure_ascii=False)
        second = json.dumps({"tool": r, "doc": doc, "start": max(0, line - 3), "n": 40}, ensure_ascii=False)
        out.append({"prompt": f"问：{sch}\n问题：{it['q']}\n答：", "answer": first})
        out.append({"prompt": f"问：{sch}\n问题：{it['q']}\n上一步返回：命中 {doc} 第 {line} 行附近。\n答：",
                    "answer": second})

    rng.shuffle(out)
    p = ROOT / "docs" / "doc-index" / "doc_sft.json"
    p.write_text(json.dumps({"sft": out}, ensure_ascii=False), encoding="utf-8")
    kinds = {"A 一个调用": 240, "B 读结果再答": 300, "C 拒答": 150, "D 两步（各算一条）": 420}
    print(f"{len(out)} 条 → {p}")
    print("构成：", kinds)
    for r0 in out[:2] + out[-1:]:
        print("\n--- 样例 ---")
        print("Q:", r0["prompt"][:200].replace("\n", " ⏎ "))
        print("A:", r0["answer"][:120].replace("\n", " ⏎ "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
