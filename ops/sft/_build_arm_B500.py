# -*- coding: utf-8 -*-
"""给 500M 建「重配比 80k」版：行为型拉满、知识/业务限流（2026-11-13）

为什么不用 B 版 200k 原样：实测 B 版里 **行为型（tool/format/honesty/eq/creative）不足 2%**，
而知识类（baike/cot/law）占 50%+。500M 吃这个配比 → 容易学成"话多、爱复读、不会用工具"。

目标构成（80k）：
  · 行为型  ≥22%（工具/格式/诚实/共情/创作，不够就重复采样补到 18k）
  · 代码    20%（16k）
  · 知识    28%（22k，baike/cot_math/k12/wikidata 混合）
  · 业务    30%（24k，法律/合同/印尼/招投标/内控/关务/镍铁/制度）
输出：/root/autodl-tmp/sft/arms500/arm_B500_{pro,gen}.json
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
KNOW = ("baike", "kb_baike", "wikidata_qa", "k12", "cot_math", "cot_zh", "logic_cot_zh")
BIZ = ("law_qa", "contract", "office", "id_regs", "bidding_engineering",
       "audit_compliance", "company_policy", "customs_trade", "nickel_smelting",
       "gb_catalog", "xiangyu", "ind_lang")
TARGET = {"behav": 18_000, "code": 16_000, "know": 22_000, "biz": 24_000}


def bucket_of(tag: str) -> str | None:
    if any(tag.startswith(x) for x in BEHAV):
        return "behav"
    if any(tag.startswith(x) for x in CODE):
        return "code"
    if any(tag.startswith(x) for x in KNOW):
        return "know"
    if any(tag.startswith(x) for x in BIZ):
        return "biz"
    return None


def load_api_extra():
    """把 api_gen 里最新的工具/格式/诚实/业务数据也拉进来（B 版没赶上这批）。"""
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
            if len(src) >= need:
                take = src[:need]
            else:                                  #: 不够就重复采样补齐
                take = src + [src[i % len(src)] for i in range(need - len(src))]
                rnd.shuffle(take)
            picked.extend(take)
            print(f"  {b:<6}取 {len(take):,}（池 {len(src):,}，{'重复补齐' if len(src) < need else '足量'}）")
        rnd.shuffle(picked)
        tags = collections.Counter(r.get("tag", "?") for r in picked)
        print(f"  合计 {len(picked):,} · top {tags.most_common(6)}")
        if a.apply:
            out = os.path.join(OUT, f"arm_B500_{base}.json")
            json.dump({"sft": picked}, io.open(out, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"  已写 {out}")
    if not a.apply:
        print("\n（dry-run）")


if __name__ == "__main__":
    main()
