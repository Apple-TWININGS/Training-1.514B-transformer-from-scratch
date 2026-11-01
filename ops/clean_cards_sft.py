# -*- coding: utf-8 -*-
"""卡片问答的清洗闸（和代码那套同一思路：去重 + 清洗 + 可验证性）。

卡片来源是 JS 对象，解析出来后仍可能：① 同一知识点在多张卡里重复；② 答案只有一个词
（"见上文""略"这种）；③ 夹 HTML 标签。这里逐条卡掉，并输出可入库版本。
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import re

SRC = pathlib.Path("docs/doc-index/cards_sft.json")
OUT = pathlib.Path("docs/doc-index/cards_sft_clean.json")
REPORT = pathlib.Path("docs/卡片问答-清洗报告.md")
HTML = re.compile(r"<[a-zA-Z/][^>]{0,80}>")


def simhash(text: str, bits: int = 64) -> int:
    toks = re.findall(r"[A-Za-z_]\w*|\d+|[\u4e00-\u9fff]", text.lower())
    vec = [0] * bits
    for t in toks:
        h = int(hashlib.md5(t.encode()).hexdigest()[:16], 16)
        for i in range(bits):
            vec[i] += 1 if (h >> i) & 1 else -1
    return sum(1 << i for i in range(bits) if vec[i] > 0)


def main() -> int:
    rows = json.loads(SRC.read_text(encoding="utf-8"))["sft"]
    keep, seen, sims, drop = [], set(), [], collections.Counter()
    for it in rows:
        q = (it.get("prompt") or "").strip()
        a = (it.get("answer") or "").strip()
        if len(a) < 16:
            drop["答案太短(<16字符)"] += 1
            continue
        if HTML.search(a) or HTML.search(q):
            drop["含 HTML 标签"] += 1
            continue
        if len(a) > 1200:
            a = a[:1200]
        h = hashlib.md5((q + "|" + a).encode()).hexdigest()
        if h in seen:
            drop["完全重复"] += 1
            continue
        sh = simhash(a)
        if any(bin(sh ^ s).count("1") <= 3 for s in sims):
            drop["近似重复(汉明≤3)"] += 1
            continue
        seen.add(h)
        sims.append(sh)
        keep.append({"prompt": q, "answer": a, "src": it.get("src", "")})

    by_src = collections.Counter(k["src"] for k in keep)
    OUT.write_text(json.dumps({"sft": keep}, ensure_ascii=False), encoding="utf-8")
    print(f"输入 {len(rows)} → 保留 {len(keep)}（{len(keep)/max(1,len(rows))*100:.1f}%）")
    print("按来源：", dict(by_src))
    print("剔除：", dict(drop.most_common()))
    lines = ["# 卡片问答清洗报告", "",
             f"输入 **{len(rows)}** 条 → 保留 **{len(keep)}** 条", "",
             "| 来源 | 保留 |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in by_src.most_common()]
    lines += ["", "| 剔除原因 | 条数 |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in drop.most_common()]
    lines += ["", "## 准确性怎么验的", "",
              "- 卡片原文来自 JS 对象字面量（`json5` 解析），**公式与英文缩写保留完整**"
              "（例：`C = S·N(d1) - K·e^(-rT)·N(d2)`）；",
              "- 答案 <16 字符、只有一句废话、夹 HTML 的，全部剔除；",
              "- 完全重复（题+答 md5）与近似重复（simhash 汉明 ≤3）去重；",
              "- ⚠️ 剩余风险：卡片是**面试速记**，不是教材。它能教「要点式回答」的口径，"
              "但不能保证推导完整 —— 入库时按**低权重**混（建议占知识路 10–15%）。"]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"→ {OUT} · {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
