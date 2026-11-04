# -*- coding: utf-8 -*-
"""按「每种内容最多留 K 份」裁语料 —— 用来在剂量曲线上补中间点。

## 为什么要有这个

`_dedup_budget.py` 的账（v4xl 229,789 行）：

    k=1 →  64,870 行（28.2%）省 71.8% 算力     ← `xlv4dd` 已经训了
    k=3 → 138,060 行（60.1%）省 39.9% 算力     ← **这条臂是它**
    k=5 → 188,057 行（81.8%）省 18.2%

k=1 最省，但**代价**（记忆掉多少）只有 `xlv4dd` 实测才知道。
如果 k=1 掉得狠、而 k=3 几乎不掉，那正确答案就是「删到 k=3」，不是「删到 k=1」。
⇒ 中间点必须实测，不能靠猜。

## 单变量

只做一件事：把每种 (问,答) 的**出现次数截到 K**（保留**前 K 次出现**，顺序不变）。
于是：

    k=1 的内容 → 1 份（9 遍）            ← 与全量、与 k=1 语料**都一样**
    k=3 的内容 → 3 份（27 遍）           ← 全量是 27 遍（一样）；k=1 语料是 9 遍
    k=20 的内容 → 3 份（27 遍）          ← 全量是 180 遍（**砍掉 85%**）

所以拿它和 `xlv4ctl`（全量）、`xlv4dd`（k=1）三点连起来，就是一条**剂量-反应曲线**。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from collections import Counter

CORP = pathlib.Path(r"D:\My Works\小模型语料\out")
SRC = CORP / "sft-qa5-v4xl.json"
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, required=True)
    a = ap.parse_args()
    K = a.cap
    out_path = CORP / f"sft-qa5-v4k{K}.json"

    blob = json.loads(SRC.read_text(encoding="utf-8"))
    rows = blob["sft"]
    counts = Counter((str(r["prompt"]), str(r["answer"])) for r in rows)
    expect = sum(min(K, c) for c in counts.values())

    #: 保留每个 key 的**前 K 次出现**（顺序不变 ⇒ 前缀性质可断言）
    seen: Counter = Counter()
    keep: list[dict] = []
    for r in rows:
        key = (str(r["prompt"]), str(r["answer"]))
        if seen[key] < K:
            seen[key] += 1
            keep.append(r)
    print(f"cap={K}：{len(rows):,} 行 → **{len(keep):,}** 行（期望 {expect:,}）")
    assert len(keep) == expect, f"条数不对：{len(keep)} != {expect}"

    #: 断言 1：每个 key 的份数 <= K
    c2 = Counter((str(r["prompt"]), str(r["answer"])) for r in keep)
    over = {k: v for k, v in c2.items() if v > K}
    print(f"  ✓ 没有任何 key 超过 {K} 份：{len(over)} 个超标")
    assert not over
    #: 断言 2：**内容一条没丢**（每对至少还在）
    lost = [k for k in counts if k not in c2]
    print(f"  ✓ 内容集合：原 {len(counts):,} 对，丢 **{len(lost)}** 对")
    assert not lost, f"有内容被删掉了：{lost[:2]}"
    #: 断言 3：保留的是**原顺序**（keep 必须是 rows 的子序列）
    j = 0
    for r in rows:
        if j < len(keep) and (str(r["prompt"]), str(r["answer"])) == (str(keep[j]["prompt"]),
                                                                     str(keep[j]["answer"])):
            j += 1
    ok_order = (j == len(keep))
    print(f"  {'✓' if ok_order else '✗'} 保留行是原语料的**子序列**（顺序没动）")
    assert ok_order

    out = dict(blob)
    out["sft"] = keep
    txt = json.dumps(out, ensure_ascii=False)
    out_path.write_text(txt, encoding="utf-8", newline="\n")
    md5 = hashlib.md5(txt.encode("utf-8")).hexdigest()
    s0, s1 = round(9 * len(rows) / 32), round(9 * len(keep) / 32)
    print(f"\n  已写 {out_path}")
    print(f"  STEPS = round(9×{len(keep):,}/32) = **{s1:,}**（全量 {s0:,}，"
          f"占 {s1/s0*100:.1f}%，省 {(1-s1/s0)*100:.1f}%）")
    print(f"  md5 = **{md5}**")
    print(f"  ★ 起臂：CORPUS=sft-qa5-v4k{K}.json EXPECT_N={len(keep)} STEPS={s1} TAG=xlv4k{K}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
