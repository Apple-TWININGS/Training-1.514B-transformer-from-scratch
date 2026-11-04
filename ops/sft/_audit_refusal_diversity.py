"""审查拒答数据的**有效多样性**（不是条数）。

为什么必须查
------------
生成器按模板拼装：A 类 20 种模板 × 几个理由模板，B/E 类理由只有 2–4 种。
所以「4,470 条」可能只有几百种**实质不同**的样本。
模型若把这几百句背下来，遇到稍有不同的盲区就不会泛化了。

判据
----
1. **答案级 SimHash**：把答案切成 64 位指纹，Hamming 距离 ≤ 3 视为近似重复
2. **prompt 级 5-gram Jaccard**：≥0.6 视为近似重复
3. 报告：条数 / 去重后条数 / 各类别的实际多样性
"""
from __future__ import annotations

import collections
import json
import pathlib
import re

SRC = pathlib.Path("/root/autodl-tmp/sft/refusal_v4.jsonl")
WS = re.compile(r"\s+")


def tokens64(text: str) -> list[int]:
    """把文本切成 64 位 SimHash 的 shingle 哈希。"""
    t = WS.sub("", text or "")
    feats = [hash(t[i:i + 4]) & 0xFFFFFFFFFFFFFFFF for i in range(max(len(t) - 3, 1))]
    return feats or [0]


def simhash(feats: list[int]) -> int:
    v = [0] * 64
    for f in feats:
        for b in range(64):
            v[b] += 1 if (f >> b) & 1 else -1
    h = 0
    for b in range(64):
        if v[b] > 0:
            h |= 1 << b
    return h


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def grams(t: str, n: int = 5) -> set[str]:
    s = WS.sub("", t or "")
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


def main() -> int:
    rows = [json.loads(l) for l in SRC.open(encoding="utf-8") if l.strip()]
    print(f"载入 {len(rows):,} 条 · {SRC.name}\n")

    #: 答案级 SimHash 去重
    seen_hashes: list[int] = []
    uniq_ans, dup_ans = [], 0
    for r in rows:
        h = simhash(tokens64(r["answer"]))
        if any(hamming(h, x) <= 3 for x in seen_hashes):
            dup_ans += 1
            continue
        seen_hashes.append(h)
        uniq_ans.append(r)

    print(f"=== 答案级去重（SimHash 64bit, Hamming≤3）===")
    print(f"  原始 {len(rows):,} · 唯一答案 {len(uniq_ans):,} · 重复 {dup_ans:,} "
          f"（{dup_ans/max(len(rows),1)*100:.1f}%）")

    #: prompt 级 Jaccard 去重
    uniq_p, dups = [], 0
    for r in rows:
        g = grams(r["prompt"])
        hit = False
        for u in uniq_p[-400:]:          #: 只看最近 400 条，控制 O(n²)
            ug = grams(u["prompt"])
            if g and ug and len(g & ug) / len(g | ug) >= 0.6:
                hit = True
                break
        if hit:
            dups += 1
        else:
            uniq_p.append(r)
    print(f"\n=== prompt 级去重（5-gram Jaccard ≥0.6）===")
    print(f"  原始 {len(rows):,} · 唯一 prompt {len(uniq_p):,} · 重复 {dups:,}")

    #: 按类别看有效多样性
    per = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["tag"]][0] += 1
    uniq_tags = collections.Counter(r["tag"] for r in uniq_ans)
    print(f"\n=== 各类有效多样性（答案级）===")
    print(f"  {'类别':16s} {'生成':>7s} {'唯一答案':>9s} {'有效率':>8s}")
    for tag, (n, _) in sorted(per.items()):
        u = uniq_tags.get(tag, 0)
        print(f"  {tag:16s} {n:7,} {u:9,} {u/max(n,1)*100:7.1f}%")

    #: 答案模板化程度：最常见的 3 个答案各出现几次
    cnt = collections.Counter(r["answer"][:60] for r in rows)
    print(f"\n=== 最高频答案前缀（前 3）===")
    for txt, n in cnt.most_common(3):
        print(f"  {n:5d} 次  {txt[:56]}")

    print(f"\n=== 结论 ===")
    ratio = len(uniq_ans) / max(len(rows), 1)
    if ratio >= 0.7:
        print(f"  ✅ 有效率 {ratio*100:.0f}%，可用于训练")
    else:
        print(f"  ⚠️ 有效率仅 {ratio*100:.0f}% —— 需要在答案侧引入更多变体，"
              f"或按唯一答案去重后再训练")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
