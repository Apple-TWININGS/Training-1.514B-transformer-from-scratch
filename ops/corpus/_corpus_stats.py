# -*- coding: utf-8 -*-
"""语料成分表 —— ① 的剂量序列必须能逐条对上，否则 A/B 不成立。

## 为什么要它

① 是单变量 A/B：`xlv4ctl`（无 engword2）vs `xlv5`（engword2 ×12）vs `xlv5x24`（×24）
vs `xlv5x48`（×48）。**「单变量」这三个字得能被数出来**：
除 `corpus:engword2` 的条数以外，其余每一个 source 的条数都必须逐字相同。

这个脚本就是数这个的。同时给出每个语料的 `N`（`_xl_arm_new.sh` 的 `EXPECT_N` 要用它，
`STEPS = round(9*N/32)` 也是从它算的 —— 这是项目规定的那条剂量律）。

用法：
    python _corpus_stats.py                      # 默认的那一串
    python _corpus_stats.py a.json b.json
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

OUT = pathlib.Path(r"D:\My Works\小模型语料\out")
#: 剂量序列 + 两条第 3 轮的臂。顺序就是「基准 → 剂量 → 其他」。
DEFAULT = [
    "sft-qa5-v4xl.json",      # xlv4ctl 的语料（基准，无 engword2）
    "sft-qa5-v5.json",        # xlv5    （engword2 ×12）
    "sft-qa5-v5x24.json",     # xlv5x24 （×24）
    "sft-qa5-v5x48.json",     # xlv5x48 （×48）—— **第 4 轮才用得上**
    "sft-qa5-v6.json",        # xlv6    （paraphrase + 杨戬修正）
    "sft-qa5-clong.json",     # xlclong （长续写）
]
#: 期望「逐条相等」的对照组（A/B 的单变量性质就靠这几行）
KEY_SOURCES = ["corpus:engword2", "corpus:paraphrase", "clong", "story"]


def stats(p: pathlib.Path) -> tuple[int, Counter]:
    d = json.loads(p.read_text(encoding="utf-8"))["sft"]
    return len(d), Counter(x.get("source") for x in d)


def main() -> int:
    names = sys.argv[1:] or DEFAULT
    rows: list[tuple[str, int, int, Counter]] = []
    for n in names:
        p = OUT / n
        if not p.is_file():
            print(f"  X {n} 不存在（{p}）")
            return 2
        N, c = stats(p)
        rows.append((n, N, round(9 * N / 32), c))

    print("=" * 96)
    print("  语料成分表（`STEPS` 按项目剂量律 `round(9*N/32)` 算）")
    print("=" * 96)
    print(f"  {'语料':<22}{'N':>10}{'STEPS':>9}{'source 数':>10}" +
          "".join(f"{k.replace('corpus:', ''):>13}" for k in KEY_SOURCES))
    print("  " + "-" * 92)
    for n, N, S, c in rows:
        print(f"  {n:<22}{N:>10,}{S:>9,}{len(c):>10}" +
              "".join(f"{c.get(k, 0):>13,}" for k in KEY_SOURCES))

    #: 单变量自检：基准之外，只有 engword2 的条数允许变
    base_n, base_N, _, base_c = rows[0]
    print(f"\n  单变量自检（基准 = {base_n}，N={base_N:,}）")
    for n, N, _, c in rows[1:]:
        keys = sorted(set(base_c) | set(c))
        diff = {k: (base_c.get(k, 0), c.get(k, 0)) for k in keys
                if base_c.get(k, 0) != c.get(k, 0)}
        only_eng = set(diff) <= {"corpus:engword2", "corpus:paraphrase", "clong"}
        dN = N - base_N
        eng = c.get("corpus:engword2", 0) - base_c.get("corpus:engword2", 0)
        tag = "✓" if only_eng else "✗"
        print(f"    {tag} {n:<22} ΔN={dN:>+8,}  Δ(engword2)={eng:>+8,}  "
              f"Δ其它来源={len([k for k in diff if k not in ('corpus:engword2','corpus:paraphrase','clong')])}")
        if not only_eng:
            for k, v in list(diff.items())[:6]:
                print(f"        {k}: {v[0]:,} → {v[1]:,}")
    print("\n  读法：① 的 A/B 只有 `Δ(engword2)` 不同才算单变量；")
    print("        其余任何一个 source 差一条，涨分就不能归给 engword2。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
