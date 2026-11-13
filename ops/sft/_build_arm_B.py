# -*- coding: utf-8 -*-
"""直接用 1.5B 的 B 版 SFT 训 500M 臂（2026-11-13）

用户口径：不搞"精华蒸馏"，**直接用 B 版数据训**，这样：
  · 数据同一份 → 能干净地测「同一套 SFT 数据在 500M 与 1.5B 上各带来什么」
  · 省事 → 不用重做配比

唯一保留的动作：**测试题泄漏剔除**（bench300 + supp200 + tool100），
判据与 `_build_500m_arms.py` 相同（问句互相包含 / 8-gram 重叠≥0.6 / 答案整句引用题面）。

产物（两条臂，对应专业版与通用版）：
  /root/autodl-tmp/sft/arms500/arm_B_pro.json    （源 sft_pro_v5.json）
  /root/autodl-tmp/sft/arms500/arm_B_gen.json    （源 sft_general_v5.json）
  /root/autodl-tmp/sft/arms500/manifest_B.json
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import re

PAIRS = {
    "arm_B_pro": "/root/autodl-tmp/sft/sft_pro_v5.json",
    "arm_B_gen": "/root/autodl-tmp/sft/sft_general_v5.json",
}
OUTDIR = "/root/autodl-tmp/sft/arms500"
TESTS = [
    "/root/repo/docs/bench/bench300-v3.json",
    "/root/autodl-tmp/bench/supp_200.json",
    "/root/autodl-tmp/bench/tool_100.json",
]
CAP = 200_000          #: 500M 用不着 64 万条，20 万已是 0.15B token


def norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s or ""))


def grams(s: str, n: int = 8) -> set:
    s = norm(s)
    return {s[i:i + n] for i in range(0, max(0, len(s) - n + 1))}


def load_tests():
    qs = []
    for p in TESTS:
        if not os.path.isfile(p):
            continue
        d = json.load(io.open(p, encoding="utf-8"))
        items = d if isinstance(d, list) else (d.get("items") or d.get("questions") or [])
        for it in items:
            q = str(it.get("q") or it.get("prompt") or "")
            if q:
                qs.append(norm(q))
    return qs


def is_leak(prompt: str, answer: str, tests, tgrams) -> bool:
    p, a = norm(prompt), norm(answer)
    gp = grams(p)
    for t, tg in zip(tests, tgrams):
        if not t:
            continue
        if t in p or p in t or (len(p) >= 18 and p[:18] == t[:18]):
            return True
        if t in a:
            return True
        if gp and len(gp & tg) / len(gp) >= 0.6:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--cap", type=int, default=CAP)
    a = ap.parse_args()
    rnd = random.Random(20261113)

    tests = load_tests()
    tgrams = [grams(t) for t in tests]
    print(f"测试题 {len(tests)} 条", flush=True)

    os.makedirs(OUTDIR, exist_ok=True)
    man = {"tests": len(tests), "arms": {}}
    for name, src in PAIRS.items():
        rows = json.load(io.open(src, encoding="utf-8"))["sft"]
        print(f"\n{name}: 源 {len(rows):,} 条", flush=True)
        seen, kept, dropped_leak, dropped_dup = set(), [], 0, 0
        for r in rows:
            k = (norm(r.get("prompt", ""))[:120], norm(r.get("answer", ""))[:120])
            if k in seen:
                dropped_dup += 1
                continue
            seen.add(k)
            if is_leak(str(r.get("prompt", "")), str(r.get("answer", "")), tests, tgrams):
                dropped_leak += 1
                continue
            kept.append(r)
        print(f"  泄漏剔除 {dropped_leak} · 自身重复 {dropped_dup} · 剩 {len(kept):,}")
        rnd.shuffle(kept)
        kept = kept[: a.cap]
        tags = collections.Counter(r.get("tag", "?") for r in kept)
        print(f"  取 {len(kept):,} 条 · top {tags.most_common(6)}")
        man["arms"][name] = {"src": os.path.basename(src), "n": len(kept),
                             "leak_dropped": dropped_leak,
                             "tags": dict(tags.most_common(12))}
        if a.apply:
            json.dump({"sft": kept}, io.open(os.path.join(OUTDIR, f"{name}.json"), "w",
                                            encoding="utf-8"), ensure_ascii=False)
            print(f"  已写 {name}.json")
    if a.apply:
        json.dump(man, io.open(os.path.join(OUTDIR, "manifest_B.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print("\nmanifest 已写")
    else:
        print("\n（dry-run）")


if __name__ == "__main__":
    main()
