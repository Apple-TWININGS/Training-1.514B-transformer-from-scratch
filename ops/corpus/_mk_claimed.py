"""把「视觉转写已完成」的书，按工作清单里的**真实标题**锚定成跳过名单。

为什么不用模糊匹配
------------------
试过「子串命中」：`算法导论` 会把《分布式算法导论》《并行算法导论》一起吞掉，
`神经网络与机器学习` 会误伤《机器学习》。宁可少跳过几本，也不能漏掉别的书。

做法：对每个关键词，只在工作清单里找**唯一命中**的那条，取它的 path stem 写进名单。
命中多于一条就打印出来让人工确认，不自动写。
"""
from __future__ import annotations

import csv
import pathlib

WL = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_ocr_worklist.csv")
OUT = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_claimed.csv")
KEYS = [
    ("离散数学及其应用", "离散数学及其应用"),
    ("深入理解计算机系统", "深入理解计算机系统"),
    ("算法导论（第3版）", "算法导论"),
    ("AI-Foundations", "AI-Foundations"),
    ("神经网络与机器学习", "神经网络与机器学习"),
    ("Computational-Complexity", "Computational-Complexity"),
]


def main():
    rows = list(csv.DictReader(open(WL, encoding="utf-8-sig", errors="replace")))
    print(f"工作清单 {len(rows)} 本\n")
    chosen = []
    for key, label in KEYS:
        hits = [r for r in rows if key.lower() in r["title"].lower()]
        print(f"{label:24s} → {len(hits)} 个匹配")
        for r in hits[:4]:
            print(f"     {r['title'][:74]}")
        if len(hits) == 1:
            chosen.append(pathlib.Path(hits[0]["path"]).stem)
            print("     ✅ 唯一命中，写入名单")
        elif len(hits) > 1:
            print("     ⚠️ 多条命中，需人工确认，先不写")
        else:
            print("     ⚠️ 无命中（可能标题写法不同），需人工确认")

    OUT.write_text("\n".join(sorted(set(chosen))) + "\n", encoding="utf-8")
    print(f"\n写入 {len(set(chosen))} 条 → {OUT}")
    for c in sorted(set(chosen)):
        print("   ", c)


if __name__ == "__main__":
    main()
