# -*- coding: utf-8 -*-
"""500M 最终配方臂：200k 数据 + 多步/状态传递硬配额（2026-11-13）

动机（来自四个臂的实测）：
  · S16 × B-200k      v3 强（47–48）但 tool 弱（9–12）
  · S12 × B-500-80k   tool 强（14）但 v3 掉（39）
  → 要的组合是：**200k 的知识量** + **多步/状态传递的硬配额**

目标 200k：
  behav 20k（tool_multistep ≥6,000 · tool_state ≥3,000 · tool_args ≥1,500
             · tool_no_call ≥1,500 · tool_refuse ≥1,200）
  code  30k · know 70k · biz 80k
输出：/root/autodl-tmp/sft/arms500/arm_B200k_ms.json
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random

SRC = "/root/autodl-tmp/sft/arms500"
API = "/root/autodl-tmp/sft/api_gen"
OUT = "/root/autodl-tmp/sft/arms500"

BEHAV = ("tool_", "loop_", "format", "refusal", "honesty", "eq", "creative")
CODE = ("code", "debug")
KNOW = ("baike", "kb_baike", "wikidata_qa", "k12", "cot_math", "cot_zh",
        "logic_cot_zh", "knowledge", "math_phys_cs", "cs408")
BIZ = ("law_qa", "contract", "office", "id_regs", "bidding_engineering",
       "audit_compliance", "company_policy", "customs_trade", "nickel_smelting",
       "gb_catalog", "xiangyu", "ind_lang", "cpa", "construction_mgmt",
       "finance_tax", "management", "equipment_mgmt")
TARGET = {"behav": 20_000, "code": 30_000, "know": 70_000, "biz": 80_000}
FLOOR = {
    "tool_multistep": 6_000,
    "tool_state": 3_000,
    "tool_args": 1_500,
    "tool_no_call": 1_500,
    "tool_refuse": 1_200,
}


def bucket_of(tag: str) -> str:
    if any(tag.startswith(x) for x in BEHAV):
        return "behav"
    if any(tag.startswith(x) for x in CODE):
        return "code"
    if any(tag.startswith(x) for x in KNOW):
        return "know"
    return "biz"


def load_api_extra():
    rows = []
    for fn in sorted(os.listdir(API)):
        if not fn.endswith(".jsonl"):
            continue
        tag = fn[:-6]
        for line in io.open(os.path.join(API, fn), encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("prompt") and r.get("answer"):
                rows.append({"prompt": r["prompt"], "answer": r["answer"], "tag": tag})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    rnd = random.Random(20261113)

    base = json.load(io.open(os.path.join(SRC, "arm_B_pro.json"), encoding="utf-8"))["sft"]
    rows = base + load_api_extra()
    seen, uniq = set(), []
    for r in rows:
        k = (str(r.get("prompt", ""))[:120], str(r.get("answer", ""))[:120])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    print(f"源 {len(base):,} + api {len(rows)-len(base):,} → 去重 {len(uniq):,}")

    pool = collections.defaultdict(list)
    for r in uniq:
        pool[bucket_of(str(r.get("tag", "")))].append(r)
    print("池 " + " · ".join(f"{k}={len(v):,}" for k, v in pool.items()))

    picked, used = [], set()
    #: 行为型：先按硬配额点名
    for tag, floor in FLOOR.items():
        cand = [r for r in pool["behav"] if r.get("tag") == tag and id(r) not in used]
        rnd.shuffle(cand)
        take = cand[:floor]
        used.update(id(x) for x in take)
        picked.extend(take)
        print(f"  floor {tag:<16}{len(take):>6,}/{floor:,}")
    rest_b = [r for r in pool["behav"] if id(r) not in used]
    rnd.shuffle(rest_b)
    picked.extend(rest_b[: max(0, TARGET["behav"] - len(picked))])
    print(f"  behav 合计 {min(TARGET['behav'], len(picked)):,}")

    for b in ("code", "know", "biz"):
        src = pool[b][:]
        rnd.shuffle(src)
        need = TARGET[b]
        take = src[:need] if len(src) >= need else src + [src[i % len(src)] for i in range(need - len(src))]
        picked.extend(take)
        print(f"  {b:<6}{len(take):,}（池 {len(src):,}）")

    rnd.shuffle(picked)
    tags = collections.Counter(r.get("tag", "?") for r in picked)
    print(f"\n合计 {len(picked):,} · top {tags.most_common(8)}")
    print(f"多步校验: multistep {tags.get('tool_multistep',0):,} · "
          f"state {tags.get('tool_state',0):,}")
    if a.apply:
        out = os.path.join(SRC, "arm_B200k_ms.json")
        json.dump({"sft": picked}, io.open(out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"已写 {out}（{os.path.getsize(out)/2**20:.0f} MB）")
    else:
        print("（dry-run）")


if __name__ == "__main__":
    main()
