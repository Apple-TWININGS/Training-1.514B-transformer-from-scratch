# -*- coding: utf-8 -*-
"""给通用版补 cot_math 到 90k，让两版条数接近（2026-11-12）

为什么要补：通用版法律少（45k vs 80k），条数差 35k。
补的必须是**通识/推理**类，不能补法律，否则就变成"专业版"了。
cot_math 是通用推理，且仓库里有 18 万条（当前两版都只用 6 万）。
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random


def key_of(r):
    return hashlib.sha1((str(r.get("prompt", "")) + "\x00" + str(r.get("answer", ""))).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="/root/autodl-tmp/sft/sft_general_v2.json")
    ap.add_argument("--src", default="/root/autodl-tmp/sft/pair_industrial_fmt_rules_c50k.json")
    ap.add_argument("--target-cot", type=int, default=90_000)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    gen = json.load(open(a.gen, encoding="utf-8"))["sft"]
    src = json.load(open(a.src, encoding="utf-8"))["sft"]
    have = {key_of(r) for r in gen}
    cur = sum(1 for r in gen if r.get("tag") == "cot_math")
    print(f"通用版现有 {len(gen):,} 条 · cot_math {cur:,}（目标 {a.target_cot:,}）")
    if cur >= a.target_cot:
        print("已达标，无需补")
        return 0
    pool = [r for r in src if r.get("tag") == "cot_math"]
    rnd.shuffle(pool)
    add = []
    for r in pool:
        if cur + len(add) >= a.target_cot:
            break
        k = key_of(r)
        if k in have:
            continue
        have.add(k)
        add.append(r)
    print(f"补入 {len(add):,} 条 cot_math")
    out = gen + add
    rnd.shuffle(out)
    tags = collections.Counter(r.get("tag", "?") for r in out)
    print(f"结果：{len(out):,} 条 · top {tags.most_common(5)}")
    if a.apply:
        json.dump({"sft": out}, open(a.gen, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"已写回 {a.gen}")
    else:
        print("（dry-run）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
