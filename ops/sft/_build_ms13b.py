# -*- coding: utf-8 -*-
"""重建 ms13（15k · 3 epoch）—— 这是最后一个实验臂（2026-11-15 06:40）

修正点（针对"很难受是正常的"这类否定性回应）：
  1. eq 类**剔除**含「是正常的 / 很正常 / 属于正常 / 这很正常 / 都正常」
  2. eq 类优先保留**先承接 + 具体动作**的样本（长度 ≥ 40 字，且含动作词）
  3. 其余桶与 ms12 同源（长答案 + 3-gram 去重）
"""
from __future__ import annotations

import collections
import io
import json
import re

SRC = "/root/autodl-tmp/sft/arms500/arm_B200k_ms5.json"
OUT = "/root/autodl-tmp/sft/arms500/ms13b_15k.json"
TARGET = 15_000

BANNED = re.compile(r"(是正常的|很正常|属于正常|这很正常|都正常|算是正常)")
ACTION = re.compile(r"(喝水|呼吸|走出去|走走|睡|洗|打给|联系|写下|列|拆|整理|"
                    r"十分钟|五分钟|今天先|今晚|明天|立刻|马上|打个电话|散步)")
MUST = {
    "eq_action2": 2000, "eq_action": 1200, "eq_second_person": 1200, "eq": 1200,
    "creative": 900, "tool_multistep": 2500, "tool_state": 1200, "tool_args": 700,
    "tool_no_call": 1000, "tool_refuse": 700, "refusal": 1000, "honest": 600,
}


def k3(txt: str) -> tuple:
    t = re.sub(r"\s+", "", str(txt))[:200]
    return tuple(t[i:i + 3] for i in range(0, max(1, len(t) - 3), 60))


def main() -> int:
    rows = json.load(io.open(SRC, encoding="utf-8"))["sft"]
    by = collections.defaultdict(list)
    for r in rows:
        by[str(r.get("tag", ""))].append(r)

    picked, seen = [], set()
    dropped_banned = 0
    for pref, n in MUST.items():
        cand = [r for t, rs in by.items() if t.startswith(pref) for r in rs]
        is_eq = pref.startswith("eq")
        if is_eq:
            good = [r for r in cand if not BANNED.search(str(r.get("answer", "")))]
            dropped_banned += len(cand) - len(good)
            #: 优先"有具体动作"且不短的
            good.sort(key=lambda r: (not bool(ACTION.search(str(r.get("answer", "")))),
                                     -len(str(r.get("answer", "")))))
            cand = good
        else:
            cand.sort(key=lambda r: -len(str(r.get("answer", ""))))
        got = 0
        for r in cand:
            k = k3(r.get("answer", ""))
            if k in seen:
                continue
            seen.add(k)
            picked.append(r)
            got += 1
            if got >= n:
                break
        print(f"  {pref:<18}{got:>5}/{n}")
    print(f"必留 {len(picked):,} · eq 因含『是正常的』剔除 {dropped_banned:,} 条")

    rest = [r for r in rows if str(r.get("tag", "")).startswith(
        ("baike", "kb_", "wikidata", "k12", "cot_", "logic_", "knowledge",
         "math_", "cs408", "law_", "contract", "office", "id_regs", "bidding",
         "audit_", "company_", "customs", "nickel", "gb_", "xiangyu", "ind_lang",
         "cpa", "construction", "finance_", "management", "equipment_"))]
    rest.sort(key=lambda r: -len(str(r.get("answer", ""))))
    for r in rest:
        if len(picked) >= TARGET:
            break
        k = k3(r.get("answer", ""))
        if k in seen:
            continue
        seen.add(k)
        picked.append(r)

    picked = picked[:TARGET]
    tags = collections.Counter(str(r.get("tag", "")) for r in picked)
    print(f"合计 {len(picked):,} 条")
    print("top tag：", tags.most_common(8))
    eq_n = sum(n for t, n in tags.items() if t.startswith("eq"))
    eq_bad = sum(1 for r in picked if str(r.get("tag", "")).startswith("eq")
                 and BANNED.search(str(r.get("answer", ""))))
    print(f"eq 类 {eq_n} 条 · 其中仍含禁用词 {eq_bad} 条（应为 0）")

    json.dump({"sft": picked}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"写出 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
