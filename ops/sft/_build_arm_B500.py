# -*- coding: utf-8 -*-
"""给 500M 建「重配比 80k」版（v2：多步交互硬配额）（2026-11-13）

评审意见（第一条）：100 题工具卷我们从第 1 掉到第 6、多步编排 0/20，
说明是"背工具名"不是"会用工具"。所以行为型里必须**点名叫多步数据占住配额**，
不能靠随机抽样碰运气。

目标 80k：
  行为 18k（含 tool_multistep ≥6,000 / tool_args ≥1,500 / tool_no_call ≥1,500 / tool_refuse ≥1,200）
  代码 16k · 知识 22k · 业务 24k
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
       "finance_tax", "management", "equipment_mgmt", "tool_state")
TARGET = {"behav": 18_000, "code": 16_000, "know": 22_000, "biz": 24_000}
BEHAV_FLOOR = {
    "tool_multistep": 6_000,
    "tool_args": 1_500,
    "tool_no_call": 1_500,
    "tool_refuse": 1_200,
}


def bucket_of(tag: str):
    if any(tag.startswith(x) for x in BEHAV):
        return "behav"
    if any(tag.startswith(x) for x in CODE):
        return "code"
    if any(tag.startswith(x) for x in KNOW):
        return "know"
    if any(tag.startswith(x) for x in BIZ):
        return "biz"
    return "biz"          #: 兜底：新 spec 不至于被静默丢掉


def load_api_extra():
    rows = []
    for fn in sorted(os.listdir(API)):
        if not fn.endswith(".jsonl"):
            continue
        tag = fn[:-6]
        if bucket_of(tag) is None:
            continue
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


def pick_behav(src, need, rnd):
    """先按硬配额点名，再随机补足。"""
    chosen, used = [], set()
    for tag, floor in BEHAV_FLOOR.items():
        cand = [r for r in src if r.get("tag") == tag and id(r) not in used]
        rnd.shuffle(cand)
        take = cand[:floor]
        used.update(id(x) for x in take)
        chosen.extend(take)
        print(f"    floor {tag:<16}{len(take):>5,}/{floor:,}")
    rest = [r for r in src if id(r) not in used]
    rnd.shuffle(rest)
    chosen.extend(rest[: max(0, need - len(chosen))])
    return chosen[:need]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    rnd = random.Random(20261113)
    extra = load_api_extra()
    print(f"api_gen 补充 {len(extra):,} 条")

    for base in ("pro", "gen"):
        p = os.path.join(SRC, f"arm_B_{base}.json")
        if not os.path.isfile(p):
            continue
        rows = json.load(io.open(p, encoding="utf-8"))["sft"] + extra
        seen, uniq = set(), []
        for r in rows:
            k = (str(r.get("prompt", ""))[:120], str(r.get("answer", ""))[:120])
            if k in seen:
                continue
            seen.add(k)
            uniq.append(r)
        pool = collections.defaultdict(list)
        for r in uniq:
            b = bucket_of(str(r.get("tag", "")))
            if b:
                pool[b].append(r)
        print(f"\n{base}: 去重后 {len(uniq):,} · 池 " +
              " · ".join(f"{k}={len(v):,}" for k, v in pool.items()))

        picked = []
        for b, need in TARGET.items():
            src = pool.get(b, [])
            if not src:
                print(f"  ⚠️ {b} 池为空")
                continue
            rnd.shuffle(src)
            if b == "behav":
                take = pick_behav(src, need, rnd)
            elif len(src) >= need:
                take = src[:need]
            else:
                take = src + [src[i % len(src)] for i in range(need - len(src))]
                rnd.shuffle(take)
            picked.extend(take)
            print(f"  {b:<6}取 {len(take):,}（池 {len(src):,}）")
        rnd.shuffle(picked)
        tags = collections.Counter(r.get("tag", "?") for r in picked)
        print(f"  合计 {len(picked):,} · top {tags.most_common(6)}")
        print(f"  多步校验: tool_multistep {tags.get('tool_multistep',0):,}")
        if a.apply:
            out = os.path.join(OUT, f"arm_B500_{base}.json")
            json.dump({"sft": picked}, io.open(out, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"  已写 {out}")
    if not a.apply:
        print("\n（dry-run）")


if __name__ == "__main__":
    main()
