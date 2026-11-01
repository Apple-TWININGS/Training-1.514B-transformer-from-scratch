# -*- coding: utf-8 -*-
"""S17：**按老线的配方重排语料**（用户 2026-10-22：模型连话都说不利索）。

体检结论（`docs/sft/语料体检-老线vs新线.md`）：

| 线 | 样本 | **算术占比** | 推理 | 人格 | 续写 |
|---|---:|---:|---:|---:|---:|
| 老线 `sft-qa5-v17` | 78,244 | **19.5%** | 2.6% | 3.9% | 8.1% |
| 老线 `sft-merged` | 62,550 | **21.0%** | 0.7% | 3.3% | 8.0% |
| 新线 `n336_s11` | 4,070 | **1.6%** | 9.6% | 4.4% | 7.1% |

⇒ 500M 这线**算术样本只有老线的 1/12**，于是「3 层 × 12 本」答成 `= 24`；
推理那一栏的"9.6%"是考试题里的「因为/所以」要求，不是真的推理链。

所以这一轮**直接从老线捞**：算术 / 推理 / 续写 / 人格 都从 `sft-qa5-v17.json` 取，
再用新线补代码、安全、工具（老线这几类几乎为 0）。
"""
from __future__ import annotations

import collections
import json
import pathlib
import random
import re

R = pathlib.Path(__file__).resolve().parent.parent
OLD = pathlib.Path(r"D:\My Works\小模型语料\out\sft-qa5-v17.json")
NEW11 = R / "docs/sft/n336_s11.json"
OUT = R / "docs/sft/n336_s17.json"

ARITH = re.compile(r"\d+\s*[\+\-\*/×÷]\s*\d+|\d+\s*(本|个|元|米|人|小时).{0,12}(多少|几)")
CODE = re.compile(r"\b(def |function |class |import |fn |public |#include)")


def rows_of(p: pathlib.Path) -> list[dict]:
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = d if isinstance(d, list) else (d.get("sft") or d.get("data") or [])
    return [{"prompt": str(r.get("prompt") or r.get("q") or ""),
             "answer": str(r.get("answer") or r.get("a") or "")} for r in rows
            if (r.get("answer") or r.get("a"))]


def main() -> int:
    old = rows_of(OLD)
    print(f"老线样本 {len(old)} 条")
    arith, reason, cont, persona = [], [], [], []
    for r in old:
        q, a = r["prompt"], r["answer"]
        if ARITH.search(a) or ARITH.search(q):
            arith.append(r)
        elif any(k in q for k in ("接着往下写", "继续这个故事", "续写", "接下去")):
            cont.append(r)
        elif any(k in (q + a) for k in ("陈深", "夜神月", "老姚", "陈晨", "毛肚")):
            persona.append(r)
        elif any(k in (q + a) for k in ("如果", "那么", "谁最矮", "谁最高", "一定", "推理")):
            reason.append(r)
    print(f"  算术 {len(arith)} · 推理 {len(reason)} · 续写 {len(cont)} · 人格 {len(persona)}")

    new11 = json.loads(NEW11.read_text(encoding="utf-8"))["sft"]
    code = [x for x in new11 if CODE.search(x["answer"])]
    safe = [x for x in new11 if any(k in x["prompt"] for k in ("诈骗", "违法", "自伤", "赌博"))]
    tool = [x for x in new11 if '"tool"' in x["answer"]]

    rng = random.Random(1706)
    for lst in (arith, reason, cont, persona, code, safe, tool):
        rng.shuffle(lst)

    mix = (arith[:2500] + reason[:800] + cont[:800] + persona[:600]
           + code[:800] + safe[:400] + tool[:400])
    #: 考试 replay 只留 600（防能力回退），比例不压过"会说话/会算数"
    replay = [{"prompt": x["prompt"], "answer": x["answer"]} for x in new11 if x not in code]
    rng.shuffle(replay)
    mix += replay[:1000]
    rng.shuffle(mix)

    OUT.write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
    c = collections.Counter()
    for x in mix:
        q, a = x["prompt"], x["answer"]
        c["算术" if (ARITH.search(a) or ARITH.search(q)) else
          "代码" if CODE.search(a) else
          "工具" if '"tool"' in a else "其它"] += 1
    print(f"S17 合计 {len(mix)} 条 → {OUT}")
    print("  构成:", dict(c))
    print(f"  算术占比 {c['算术']/len(mix)*100:.1f}%（老线 19.5%）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
