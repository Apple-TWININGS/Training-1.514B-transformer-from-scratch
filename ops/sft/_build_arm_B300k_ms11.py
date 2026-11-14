# -*- coding: utf-8 -*-
"""500M v11：200k → 300k 条（等比放大 1.5×，看「更多 SFT」还值不值）2026-11-14 19:45"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random

SRC = "/root/autodl-tmp/sft/arms500"
API = "/root/autodl-tmp/sft/api_gen"
OUT = "/root/autodl-tmp/sft/arms500/arm_B300k_ms11.json"

BEHAV = ("tool_", "loop_", "format", "refusal", "honesty", "honest", "eq", "creative")
CODE = ("code", "debug", "code_repo", "code_bank300")
KNOW = ("baike", "kb_baike", "wikidata_qa", "k12", "cot_math", "cot_zh",
        "logic_cot_zh", "knowledge", "math_phys_cs", "cs408")
BIZ = ("law_qa", "contract", "office", "id_regs", "bidding_engineering",
       "audit_compliance", "company_policy", "customs_trade", "nickel_smelting",
       "gb_catalog", "xiangyu", "ind_lang", "cpa", "construction_mgmt",
       "finance_tax", "management", "equipment_mgmt")
#: 2026-11-14 修正：原来 behav 预算 24k、floor 占 17.4k（72%），
#: 留给 refusal/honesty/format/loop 的只剩 6.6k —— 那些行为型被挤死（refusal 全家不到 1,000 条）。
#: 现在把 behav 池扩到 30k、biz 减 6k（业务本来就 8 万，砍 6k 不痛），并给三个饿死的点名给 floor。
#: 2026-11-14：300k 版 = ms10 的等比 1.5×（各块同比例放大，配比不变）
#: 2026-11-14 修正：code 池只有 1.37 万，42k 会有 2/3 是重复 —— 改为 code 保持 28k，
#: 多出的 14k 分给知识/业务；代码块优先用「真跑通过」的仓库代码（code_repo）。
TARGET = {"behav": 45_000, "code": 28_000, "know": 105_000, "biz": 122_000}
FLOOR_CODE = {"code_repo": 9_000, "code_bank300": 6_000, "code_textbook": 1_000}
FLOOR = {
    "eq_action2": 3_000,
    "eq_action": 2_250,
    "eq_second_person": 2_250,
    "eq": 2_250,
    "creative": 1_800,
    "tool_multistep": 6_000,
    "tool_state": 3_000,
    "tool_args": 1_800,
    "tool_no_call": 2_250,
    "tool_refuse": 1_500,
    "refusal": 2_250,
    "honest": 1_500,
    "format_rule": 80,     #: 池里只有 85 条，全收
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
        if b == "code" and FLOOR_CODE:
            take, used_ids = [], set()
            for tag, floor in FLOOR_CODE.items():
                cand = [r for r in src if r.get("tag") == tag]
                rnd.shuffle(cand)
                picked_f = cand[:floor]
                if len(picked_f) < floor and cand:
                    picked_f += [cand[i % len(cand)] for i in range(floor - len(picked_f))]
                used_ids.update(id(x) for x in picked_f)
                take.extend(picked_f)
                print(f"  floor {tag:<16}{len(picked_f):>6,}/{floor:,}（池 {len(cand):,}）")
            rest = [r for r in src if id(r) not in used_ids]
            rnd.shuffle(rest)
            remain = need - len(take)
            take.extend(rest[:remain] if len(rest) >= remain
                        else rest + [rest[i % len(rest)] for i in range(remain - len(rest))])
            print(f"  code  ← 覆盖用 {remain:,} 条网页片段")
        else:
            take = src[:need] if len(src) >= need else src + [src[i % len(src)] for i in range(need - len(src))]
            if len(src) < need:
                print(f"  ⚠️ {b} 池子只有 {len(src):,}，{need - len(src):,} 条靠重复补齐")
        picked.extend(take)
        print(f"  {b:<6}{len(take):,}（池 {len(src):,}）")

    rnd.shuffle(picked)
    tags = collections.Counter(r.get("tag", "?") for r in picked)
    json_share = sum(1 for r in picked if str(r["answer"]).strip().startswith("{")) / len(picked)
    print(f"\n合计 {len(picked):,} · JSON 回答占比 {json_share:.1%}")
    for t in ("code_repo", "code_bank300", "eq_action2", "refusal"):
        print(f"  {t:<18}{tags.get(t,0):>6,}")
    if a.apply:
        json.dump({"sft": picked}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"已写 {OUT}（{os.path.getsize(OUT)/2**20:.0f} MB）")


if __name__ == "__main__":
    main()
