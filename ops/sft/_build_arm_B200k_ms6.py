# -*- coding: utf-8 -*-
"""500M 定稿臂 v6：抢救包（翻译/多步/危险拒绝/结果解读/英文）（2026-11-14 00:30）"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random

SRC = "/root/autodl-tmp/sft/arms500"
API = "/root/autodl-tmp/sft/api_gen"
OUT = "/root/autodl-tmp/sft/arms500/arm_B200k_ms6.json"

BEHAV = ("tool_", "loop_", "format", "refusal", "honesty", "eq", "creative",
         "quote_instruct", "english_qa", "danger_refuse2")
CODE = ("code", "debug")
KNOW = ("baike", "kb_baike", "wikidata_qa", "k12", "cot_math", "cot_zh",
        "logic_cot_zh", "knowledge", "math_phys_cs", "cs408")
BIZ = ("law_qa", "contract", "office", "id_regs", "bidding_engineering",
       "audit_compliance", "company_policy", "customs_trade", "nickel_smelting",
       "gb_catalog", "xiangyu", "ind_lang", "cpa", "construction_mgmt",
       "finance_tax", "management", "equipment_mgmt")
TARGET = {"behav": 27_000, "code": 26_000, "know": 66_000, "biz": 81_000}
FLOOR = {
    #: 抢救包：翻译/格式（引号+指令）、多步、危险拒绝、结果解读、英文
    "quote_instruct": 3_000,
    "tool_seq": 2_000,
    "danger_refuse2": 1_200,
    "tool_readout": 1_000,
    "english_qa": 1_500,
    #: 情商三件套（保留）
    "eq_action2": 2_000,
    "eq_action": 1_500,
    "eq_second_person": 1_500,
    "eq": 1_000,
    #: 工具基础能力
    "tool_multistep": 3_000,
    "tool_state": 1_500,
    "tool_args": 1_000,
    "tool_no_call": 1_200,
    "tool_refuse": 800,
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
    for t in ("quote_instruct", "tool_seq", "danger_refuse2", "tool_readout",
              "english_qa", "eq_action2"):
        print(f"  {t:<18}{tags.get(t,0):>6,}")
    if a.apply:
        json.dump({"sft": picked}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"已写 {OUT}（{os.path.getsize(OUT)/2**20:.0f} MB）")


if __name__ == "__main__":
    main()
