# -*- coding: utf-8 -*-
"""500M 受控 composition 实验（ms14）：只把 20k 从业务搬到知识（2026-11-15）

与 ms5 的唯一差异：TARGET biz 80,000 → 60,000、know 68,000 → 88,000。
behav 24k / code 28k / floors 全部不变，总条数仍 200,000，训练步数仍 6,250。
这是论文 M2 要求的「同 trunk、同预算、只改 mixture」的直接证据。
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
OUT = "/root/autodl-tmp/sft/arms500/arm_B200k_ms14.json"

BEHAV = ("tool_", "loop_", "format", "refusal", "honesty", "eq", "creative")
CODE = ("code", "debug")
KNOW = ("baike", "kb_baike", "wikidata_qa", "k12", "cot_math", "cot_zh",
        "logic_cot_zh", "knowledge", "math_phys_cs", "cs408")
BIZ = ("law_qa", "contract", "office", "id_regs", "bidding_engineering",
       "audit_compliance", "company_policy", "customs_trade", "nickel_smelting",
       "gb_catalog", "xiangyu", "ind_lang", "cpa", "construction_mgmt",
       "finance_tax", "management", "equipment_mgmt")
#: 受控实验：只动这两个数（业务 80k→60k，知识 68k→88k），其余与 ms5 完全一致
TARGET = {"behav": 24_000, "code": 28_000, "know": 88_000, "biz": 60_000}
FLOOR = {
    "eq_action2": 2_000,
    "eq_action": 1_500,
    "eq_second_person": 1_500,
    "eq": 1_500,
    "creative": 1_200,
    "tool_multistep": 4_000,
    "tool_state": 2_000,
    "tool_args": 1_200,
    "tool_no_call": 1_500,
    "tool_refuse": 1_000,
}


def bucket_of(tag: str) -> str:
    if any(tag.startswith(x) for x in BEHAV):
        return "behav"
    if any(tag.startswith(x) for x in CODE):
        return "code"
    if any(tag.startswith(x) for x in KNOW):
        return "know"
    return "biz"


def load_all():
    rows = list(json.load(io.open(os.path.join(SRC, "arm_B_pro.json"),
                                  encoding="utf-8"))["sft"])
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

    rows = load_all()
    seen, uniq = set(), []
    for r in rows:
        k = (str(r.get("prompt", ""))[:120], str(r.get("answer", ""))[:120])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    print(f"源 {len(rows):,} → 去重 {len(uniq):,}")

    pool = collections.defaultdict(list)
    for r in uniq:
        pool[bucket_of(str(r.get("tag", "")))].append(r)

    picked, used = [], set()
    for tag, floor in FLOOR.items():
        cand = [r for r in pool["behav"] if r.get("tag") == tag and id(r) not in used]
        rnd.shuffle(cand)
        take = cand[:floor]
        used.update(id(x) for x in take)
        picked.extend(take)
        print(f"  floor {tag:<18}{len(take):>6,}/{floor:,}")
    rest = [r for r in pool["behav"] if id(r) not in used]
    rnd.shuffle(rest)
    picked.extend(rest[: max(0, TARGET["behav"] - len(picked))])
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
    json_share = sum(1 for r in picked if str(r["answer"]).strip().startswith("{")) / len(picked)
    print(f"\n合计 {len(picked):,} · JSON 回答占比 {json_share:.1%}")
    for t in ("eq_action2", "eq_action", "eq_second_person", "eq"):
        print(f"  {t:<18}{tags.get(t,0):>6,}")
    if a.apply:
        json.dump({"sft": picked}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"已写 {OUT}（{os.path.getsize(OUT)/2**20:.0f} MB）")


if __name__ == "__main__":
    main()
