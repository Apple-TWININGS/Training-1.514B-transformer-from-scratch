# -*- coding: utf-8 -*-
"""「删多少 ⇒ 省多少算力 ⇒ 能换多少新语料」的账，一次算清（可对账）。

## 模型（三条，全部来自本项目已实测的东西）

1. **剂量律**：`STEPS = round(9 × N / 32)`，`batch=32`，`epoch=9`
   ⇒ 每一「行」被看 9 遍；出现 k 次的内容被看 **9k** 遍（重复=训练量，不是副本）。
2. **算力** ∝ STEPS（别的都一样：init / lr / batch / seq-len / amp）。
3. **新语料也按同样的剂量律**：新加 N_new 行，就要多 `9×N_new/32` 步。

于是「等算力换新料」这句话可以写成一条等式：

    保留阈值 k 后 STEPS_k = round(9 × N_k / 32)      （N_k = 只留重复次数 ≤ k 的行）
    省下的步数        = STEPS_旧 − STEPS_k
    这些步数能装多少**新**行 = (STEPS_旧 − STEPS_k) × 32 / 9

⚠️ 但这里有个**必须一起报的代价**：删掉重复就是砍掉曝光。
   `_recall_ruler.jsonl` 量的正是这条代价（k=1/3–4/5–19/20–99/≥100 五档）。
   **只报省的算力不报代价，等于自己给自己打分** —— 所以这张表和记忆分数要一起看。
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

CORP = pathlib.Path(r"D:\My Works\小模型语料\out")
BASE = "sft-qa5-v4xl.json"
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def steps_of(n: int) -> int:
    return round(9 * n / 32)


def main() -> int:
    rows = json.loads((CORP / BASE).read_text(encoding="utf-8"))["sft"]
    n0 = len(rows)
    k_of = Counter((str(r["prompt"]), str(r["answer"])) for r in rows)
    print(f"基准 {BASE}：{n0:,} 行 · {len(k_of):,} 对不同的 (问,答)")
    print(f"  剂量律 STEPS = round(9N/32)，基准 STEPS = {steps_of(n0):,}\n")

    ks = sorted(set(k_of.values()))
    ths = [1, 2, 3, 4, 5, 8, 10, 20, max(ks)]
    print(f"  口径：**每种内容最多留 k 份**（`rows = Σ min(k, 出现次数)`）")
    print(f"        · k=1 就是我去重臂实际训的那份（必须等于 {len(k_of):,} 行 —— 底下有自检）")
    print(f"        · k=∞ 就是原样\n")
    print(f"  {'最多留 k 份':<12}{'保留行数':>10}{'占原':>8}{'丢掉':>9}{'STEPS':>9}"
          f"{'算力占比':>9}{'省下':>7}{'等算力能加的新行':>17}")
    print("  " + "-" * 82)
    for th in ths:
        keep = sum(min(th, c) for c in k_of.values())
        st = steps_of(keep)
        freed = steps_of(n0) - st
        new_rows = freed * 32 // 9
        label = f"k={th}" + ("（=原样）" if th == max(ks) else ("（=去重臂）" if th == 1 else ""))
        print(f"  {label:<12}{keep:>10,}{keep/n0*100:>7.1f}%{n0-keep:>9,}{st:>9,}"
              f"{st/steps_of(n0)*100:>8.1f}%{freed/steps_of(n0)*100:>6.1f}%{new_rows:>17,}")
    #: 自检：k=1 必须正好等于「不同 (问,答) 对数」= 去重语料的 N
    chk = sum(min(1, c) for c in k_of.values())
    print(f"\n  自检：k=1 口径算出来 {chk:,} 行，去重语料 `sft-qa5-v4dd.json` 实际是 64,870 行 "
          f"⇒ {'✓ 对得上' if chk == 64870 else '✗ **对不上，口径有错**'}")
    assert chk == 64870, "k=1 与去重臂的对不上，表里的口径错了"

    #: 逐阈值把「代价」也放在旁边（数字来自 `xlv4ctl` 已量过的那一版尺子，标注清楚）
    print(f"\n  ★ 一起报的**代价**（`xlv4ctl` 的记忆尺子，旧版 4 组×40 的读数）：")
    print(f"      k=1       31/40      ← 去重后**不变**（本来就只有 9 遍曝光）")
    print(f"      k=3–4     未量（新尺子补的中间点）")
    print(f"      k=5–19    23/40      ← 去重前 45–171 遍 → 9 遍")
    print(f"      k=20–99   39/40      ← 去重前 180–891 遍 → 9 遍")
    print(f"      k≥100      8/11      ← 去重前 3600+ 遍 → 9 遍")
    print(f"     ⇒ 「k≤1 才免费、k≥5 有代价」这条**要靠 xlv4dd 的实测**来定，"
          f"上面的表只给算力那一半。")

    #: 今晚实际怎么花的：GPU0 那条道上跑了两条臂
    print(f"\n  ★ 今晚 GPU0 实际用法（同一段墙钟）：")
    print(f"      xlv4dd  STEPS=18,245   （纯去重臂，量的就是上面那份代价）")
    print(f"      xlv8    STEPS=19,657   （去重 65,518 + 新料 4,374）")
    print(f"      合计    37,902 步 = 旧口径单臂 64,628 步的 {37902/64628*100:.1f}%")
    print(f"     ⇒ 同样的时间跑了**两条**臂（其中一条带新语料），还剩下 "
          f"{(1-37902/64628)*100:.1f}% 的额度没用掉。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
