# -*- coding: utf-8 -*-
"""500M 代码教材臂 v9：ms8 配方 + code_bank300 6,000（300 题 × 6 问法，执行验证）（2026-11-14 14:25）"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random

SRC = "/root/autodl-tmp/sft/arms500"
API = "/root/autodl-tmp/sft/api_gen"
OUT = "/root/autodl-tmp/sft/arms500/arm_B200k_ms9.json"

BEHAV = ("tool_", "loop_", "format", "refusal", "honesty", "eq", "creative")
CODE = ("code", "debug", "code_textbook", "code_bank300")
KNOW = ("baike", "kb_baike", "wikidata_qa", "k12", "cot_math", "cot_zh",
        "logic_cot_zh", "knowledge", "math_phys_cs", "cs408")
BIZ = ("law_qa", "contract", "office", "id_regs", "bidding_engineering",
       "audit_compliance", "company_policy", "customs_trade", "nickel_smelting",
       "gb_catalog", "xiangyu", "ind_lang", "cpa", "construction_mgmt",
       "finance_tax", "management", "equipment_mgmt")
TARGET = {"behav": 24_000, "code": 28_000, "know": 68_000, "biz": 80_000}
#: 代码块里的硬配额：执行验证过的教材数据（每条都真的跑得通）
FLOOR_CODE = {"code_bank300": 6_000, "code_textbook": 1_000}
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
        take = []
        if b in ("code",) and FLOOR_CODE:
            used_ids = set()
            for tag, floor in FLOOR_CODE.items():
                cand = [r for r in src if r.get("tag") == tag]
                rnd.shuffle(cand)
                picked_floor = cand[:floor]
                if len(picked_floor) < floor:      # 池子不够就循环补齐（重复是刚需）
                    picked_floor += [cand[i % len(cand)] for i in range(floor - len(picked_floor))]
                used_ids.update(id(x) for x in picked_floor)
                take.extend(picked_floor)
                print(f"  floor {tag:<16}{len(picked_floor):>6,}/{floor:,}")
            rest = [r for r in src if id(r) not in used_ids]
            rnd.shuffle(rest)
            remain = need - len(take)
            take.extend(rest[:remain] if len(rest) >= remain
                        else rest + [rest[i % len(rest)] for i in range(remain - len(rest))])
        else:
            take = src[:need] if len(src) >= need else src + [src[i % len(src)] for i in range(need - len(src))]
        picked.extend(take)
        print(f"  {b:<6}{len(take):,}（池 {len(src):,}）")

    rnd.shuffle(picked)
    tags = collections.Counter(r.get("tag", "?") for r in picked)
    json_share = sum(1 for r in picked if str(r["answer"]).strip().startswith("{")) / len(picked)
    print(f"\n合计 {len(picked):,} · JSON 回答占比 {json_share:.1%}")
    for t in ("code_bank300", "code_textbook", "eq_action2", "eq_action"):
        print(f"  {t:<18}{tags.get(t,0):>6,}")
    if a.apply:
        json.dump({"sft": picked}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"已写 {OUT}（{os.path.getsize(OUT)/2**20:.0f} MB）")


if __name__ == "__main__":
    main()
