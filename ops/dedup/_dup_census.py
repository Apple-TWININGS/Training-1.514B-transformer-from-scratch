# -*- coding: utf-8 -*-
"""语料里的**重复**到底有多少 —— 为「删重复题面」这个决定先把代价数出来。

今晚的剂量实验刚证明：**重复没用**（×12 → ×24 一点额外的都没给，
泛化列反而回落到地板）。而语料里的事实类是 **×20 重复**。
所以「删掉重复」不是拍脑袋 —— 它是有依据的；但**代价必须先数出来**。
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

CORP = pathlib.Path(r"D:\My Works\小模型语料\out")
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def q_of(p) -> str:
    p = str(p or "")
    for pre in ("问：", "问:"):
        if p.startswith(pre):
            p = p[len(pre):]
            break
    p = p.rstrip()
    for suf in ("答：", "答:"):
        if p.endswith(suf):
            p = p[:-len(suf)]
            break
    return p.strip()


def main() -> int:
    for name in ("sft-qa5-v4xl.json", "sft-qa5-v7.json"):
        p = CORP / name
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))["sft"]
        n = len(d)
        #: 「重复」有两种读法，都数出来 —— 它们要删的东西不一样
        #:  A 只看**题面**重复（同题不同答也算重复）
        #:  B 看**(问,答) 对**重复（真正一字不差的复制）
        qc = Counter(q_of(r.get("prompt")) for r in d)
        pc = Counter((q_of(r.get("prompt")), str(r.get("answer", ""))) for r in d)
        print("=" * 88)
        print(f"  {name}  N={n:,}")
        print("=" * 88)
        print(f"  不同的**题面**：{len(qc):,}  ⇒ 若只按题面去重，会删掉 "
              f"**{n - len(qc):,}** 行（{(n - len(qc)) / n * 100:.1f}%）")
        print(f"  不同的**(问,答) 对**：{len(pc):,}  ⇒ 按这个去重，会删掉 "
              f"**{n - len(pc):,}** 行（{(n - len(pc)) / n * 100:.1f}%）")
        print()
        print(f"  重复次数分布（按 (问,答) 对）：")
        cnt = Counter(pc.values())
        for k in sorted(cnt)[:8]:
            print(f"      出现 {k:>4} 次的：{cnt[k]:>7,} 对  （占 "
                  f"{cnt[k] * k / n * 100:>5.1f}% 的行）")
        print(f"      出现 ≥20 次的：{sum(v for k, v in cnt.items() if k >= 20):,} 对")
        #: 删重复之后语料缩多少、步数变多少 —— 决定要不要重训
        for label, keep in (("只按题面去重（全去）", len(qc)), ("按 (问,答) 去重（全去）", len(pc))):
            print(f"\n  {label}：N {n:,} → **{keep:,}** · "
                  f"STEPS(epoch9) {round(9 * n / 32):,} → **{round(9 * keep / 32):,}**")

        #: ⚠️ **全去是错的**。项目自己量过：一个 (问,答) 对**重复 6~10 次就逐字复现**
        #:    —— 而考卷那 39 道英语恰好是靠这个拿到的（×12 → 39/39）。
        #:    所以真正该问的是「**留几次才够**」，不是「删不删」。
        #:    下面把**封顶**（每个 (问,答) 对最多留 k 次）的代价数出来。
        print(f"\n  ★ 封顶方案（每个 (问,答) 对最多留 k 次）—— 这才是有依据的删法：")
        print(f"      {'封顶 k':>7}{'留下 N':>11}{'删掉':>11}{'删掉占比':>10}{'STEPS':>9}")
        for k in (1, 3, 5, 8, 10, 12, 20):
            keep = sum(min(v, k) for v in pc.values())
            print(f"      {k:>7}{keep:>11,}{n - keep:>11,}{(n - keep) / n * 100:>9.1f}%"
                  f"{round(9 * keep / 32):>9,}")
        print("      （参考：项目实测「重复 6~10 次即逐字复现」⇒ k=8 或 10 是有依据的低点；")
        print("        今晚实测「×12 与 ×24 无差」⇒ 超过 12 次的那部分**肯定是白算**）")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
