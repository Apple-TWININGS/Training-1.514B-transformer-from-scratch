# -*- coding: utf-8 -*-
"""最后一道：**每个批次的题面形状是否与它自己的任务说明一致**。

## 为什么这一道能抓住「临时文件串味」

批次 2 的作者提醒：`_part1..6.txt` 是多个子任务共用的临时名，被并发覆盖过。
如果某个批次是**从 `_part*.txt` 拼装**出来的，它的交付文件里就会混进**别的批次形状**的题。

判据：每个文件有它自己该有的形状词。若某个文件里出现大量「不属于它形状」的题，
那就是串味。这里用的**不是**"有没有别的领域的词"（领域会天然重叠，比如冰箱），
而是**题面的形状标记**（`判断：` / `先给结论` / `分哪几个环节` / `举两个` / `按顺序说`）。

⇒ 形状是**任务定的**，串味一定会破坏它；领域不会。
"""
from __future__ import annotations

import pathlib
import re
import sys

G = pathlib.Path(__file__).resolve().parent
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

#: 文件名 → 它**应该**出现的形状标记（任一命中即算合规）
#: ⚠️ 这份表今天已经补过**四次**：每次都是我的标记表不全，把正当写法判成"异形状"。
#:    补的都是**真实存在的写法**，不是把判据放宽到没意义：
#:      「两方面」「各自」（instr_a）· 「用两个字回答」（format_len，字数约束那一档）
#:      「结论：/理由：/例外：」· 「先…再…然后」· 「做法：」
#:    ⇒ 判据太窄会把好数据判成坏数据，然后人会去修本来没错的东西。**宁可先看原话。**
EXPECT = {
    "shape_batch_1.txt": ["判断：", "按顺序说"],
    "shape_batch_2.txt": ["先给结论", "有什么区别", "各自"],
    "shape_batch_3.txt": ["分哪几个环节", "判断："],
    "shape_batch_4.txt": ["举两个", "有什么区别", "不超过", "三句话", "分三点"],
    "shape_batch_5.txt": ["按顺序说", "判断：", "讲的方式", "不超过"],
    "instr_multi_qa_a.txt": ["判断", "分别", "并说明", "举", "两方面", "各自",
                             "先给结论", "一起说"],
    "instr_multi_qa_b.txt": ["并说明", "区别", "分别", "先", "各方面", "各自"],
    "format_len_qa.txt": ["不超过", "三句话", "分三点", "只回答", "用两个字", "用一个字",
                          "用三个字", "用一句话", "个字回答", "个字说明"],
}


def main() -> int:
    allfile: dict[str, set[str]] = {}
    print(f"{'文件':<24}{'条数':>6}{'本形状':>8}{'异形状':>8}   结论")
    bad_total = 0
    for fn, marks in EXPECT.items():
        p = G / fn
        if not p.is_file():
            continue
        rows = []
        for blk in p.read_text(encoding="utf-8").split("\n\n"):
            blk = blk.strip()
            if blk.startswith("问："):
                rows.append(blk[2:].split("\n答：")[0])
        allfile[fn] = set(rows)
        hit = [q for q in rows if any(m in q for m in marks)]
        miss = [q for q in rows if not any(m in q for m in marks)]
        ok = len(miss) <= max(2, len(rows) * 0.05)
        bad_total += 0 if ok else len(miss)
        print(f"{fn:<24}{len(rows):>6}{len(hit):>8}{len(miss):>8}   "
              f"{'✓' if ok else '⚠️ 有异形状题'}")
        if not ok:
            for q in miss[:4]:
                print(f"      ✗ {q[:60]}")
    print(f"\n{'✓ 每个文件的形状都与自己的任务一致（没有串味）' if not bad_total else f'⚠️ {bad_total} 条形状不符 —— 要查'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
