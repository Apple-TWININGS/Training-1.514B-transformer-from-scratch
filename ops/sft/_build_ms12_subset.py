# -*- coding: utf-8 -*-
"""从 ms5 的 200k 里挑高质量子集（30k / 15k）2026-11-15 05:20

思路（按"0.5B 容量有限 → 少而精"）：
  1. 必留桶（行为/工具/格式/代码题库），按配额截断
  2. 知识/业务用**长答案 + 高多样性**筛选，并做 3-gram 去重
  3. 输出 ms12_30k.json / ms13_15k.json，训练 2–3 epoch
"""
from __future__ import annotations

import collections
import io
import json
import re

SRC = "/root/autodl-tmp/sft/arms500/arm_B200k_ms5.json"

MUST = {   #: tag 前缀 -> 条数
    "eq_action2": 2000, "eq_action": 1200, "eq_second_person": 1000, "eq": 1200,
    "creative": 900, "tool_multistep": 3000, "tool_state": 1500, "tool_args": 900,
    "tool_no_call": 1200, "tool_refuse": 800, "refusal": 1200, "honest": 800,
    "format": 600, "code_repo": 900, "code_bank300": 1500, "code_textbook": 300,
}
FILL = 30_000


def key_3gram(txt: str, k: int = 60) -> tuple:
    t = re.sub(r"\s+", "", txt)[:200]
    return tuple(t[i:i + 3] for i in range(0, max(1, len(t) - 3), k))


def main() -> int:
    rows = json.load(io.open(SRC, encoding="utf-8"))["sft"]
    print(f"源 {len(rows):,} 条")
    by_tag = collections.defaultdict(list)
    for r in rows:
        by_tag[str(r.get("tag", ""))].append(r)

    picked, seen = [], set()
    #: 1) 必留桶
    for pref, n in MUST.items():
        cand = [r for t, rs in by_tag.items() if t.startswith(pref) for r in rs]
        cand.sort(key=lambda r: -len(str(r.get("answer", ""))))     #: 长答案优先
        got = 0
        for r in cand:
            k = key_3gram(str(r.get("answer", "")))
            if k in seen:
                continue
            seen.add(k)
            picked.append(r)
            got += 1
            if got >= n:
                break
        print(f"  {pref:<18}{got:>5}/{n}")
    print(f"必留合计 {len(picked):,}")

    #: 2) 用知识/业务按"答案长度 + 3-gram 去重"补足
    rest = [r for r in rows if str(r.get("tag", "")).startswith(
        ("baike", "kb_", "wikidata", "k12", "cot_", "logic_", "knowledge",
         "math_", "cs408", "law_", "contract", "office", "id_regs", "bidding",
         "audit_", "company_", "customs", "nickel", "gb_", "xiangyu", "ind_lang",
         "cpa", "construction", "finance_", "management", "equipment_"))]
    rest.sort(key=lambda r: -len(str(r.get("answer", ""))))
    for r in rest:
        if len(picked) >= FILL:
            break
        k = key_3gram(str(r.get("answer", "")))
        if k in seen:
            continue
        seen.add(k)
        picked.append(r)

    print(f"合计 {len(picked):,} 条（目标 {FILL:,}）")
    tags = collections.Counter(str(r.get("tag", "")) for r in picked)
    print("top tag：", tags.most_common(8))

    for n, out in ((30_000, "/root/autodl-tmp/sft/arms500/ms12_30k.json"),
                   (15_000, "/root/autodl-tmp/sft/arms500/ms13_15k.json")):
        sub = picked[:n]
        json.dump({"sft": sub}, io.open(out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"写出 {out} · {len(sub):,} 条 · "
              f"{sum(len(str(r.get('answer',''))) for r in sub)/1024/1024:.1f} MB 文本")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
