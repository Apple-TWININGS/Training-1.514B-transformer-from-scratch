# -*- coding: utf-8 -*-
"""盘点「数学/物理/计算机/大模型」在 v5 专业版里到底有多少（按 tag + 关键词两路）。"""
import collections
import io
import json
import re
import sys

SFT = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/sft/sft_pro_v5.json"
rows = json.load(io.open(SFT, encoding="utf-8"))["sft"]
tags = collections.Counter(r.get("tag", "?") for r in rows)
print(f"{SFT.split('/')[-1]}: {len(rows):,} 条\n")

print("== 按 tag（直接就是知识/学科类） ==")
for t in sorted(tags, key=lambda k: -tags[k]):
    if any(x in t for x in ("baike", "k12", "wikidata", "notes", "math", "phys",
                            "cs", "tsinghua", "cot", "code", "knowledge", "city")):
        print(f"  {t:<22}{tags[t]:>8,}")

print("\n== 按关键词（在正文里命中，抽样 15 万条推算） ==")
import random
rnd = random.Random(0)
sample = rnd.sample(rows, 150_000) if len(rows) > 150_000 else rows
KW = {
    "数学": r"(函数|积分|导数|概率|矩阵|线性代数|数列|几何|微积分|方程)",
    "物理": r"(速度|加速度|牛顿|电场|磁场|热力学|量子|相对论|动量|电路)",
    "计算机": r"(算法|数据结构|操作系统|计算机网络|数据库|编译|指针|进程|线程|TCP|内存)",
    "大模型": r"(Transformer|注意力机制|预训练|微调|LoRA|RLHF|token|embedding|大模型|LLM)",
    "计算机-百科tag": r"(baike_计算机)",
    "数学-百科tag": r"(baike_数学)",
    "物理-百科tag": r"(baike_物理)",
}
for name, pat in KW.items():
    if name.endswith("tag"):
        continue
    rx = re.compile(pat, re.I)
    hit = sum(1 for r in sample
              if rx.search(str(r.get("prompt", "")) + " " + str(r.get("answer", ""))[:400]))
    print(f"  {name:<8}抽样命中 {hit:>6,} → 推算 {int(hit*len(rows)/len(sample)):>8,}")

print("\n== 样例（大模型/计算机） ==")
n = 0
for r in rows:
    s = str(r.get("prompt", "")) + str(r.get("answer", ""))
    if re.search(r"(Transformer|注意力|预训练|LoRA|RLHF)", s, re.I) and n < 3:
        print(f"  [{r.get('tag')}] {str(r.get('prompt'))[:50]}")
        print(f"      → {str(r.get('answer'))[:70]}")
        n += 1
