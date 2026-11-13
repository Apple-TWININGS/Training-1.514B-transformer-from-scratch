# -*- coding: utf-8 -*-
"""把 1.5B 的 SFT 精华抽成 2–3 个 500M 臂，**先做测试题泄漏排除**（2026-11-13）

用户口径：
  · 从 1.5B 的 SFT（B 版）里抽「精华」，训 2–3 个 500M 臂
  · **绝对不能把测试题原题放进去**

泄漏判据（任一命中即剔除）：
  ① 与任一测试题「问句」的归一化字符串互相包含，或首 40 字相同
  ② 与任一测试题「问句」的字符 8-gram 重叠 ≥ 0.6
  ③ SFT 答案里出现测试题的完整问句（≥ 24 字连续）
  同时对 SFT 自身去重（prompt 前 120 字 + answer 前 120 字）。

产物：
  /root/autodl-tmp/sft/arms500/arm_dom.json    专业域（印尼/招投标/内控/关务/镍铁/制度）
  /root/autodl-tmp/sft/arms500/arm_core.json   通识行为（工具/格式/诚实/共情/创作/知识）
  /root/autodl-tmp/sft/arms500/arm_code.json   代码工具（代码/工具/格式/调试）
  /root/autodl-tmp/sft/arms500/manifest.json   每臂条数、tag 分布、剔除的泄漏条数
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import re

SRC = "/root/autodl-tmp/sft/sft_pro_v5.json"
OUTDIR = "/root/autodl-tmp/sft/arms500"
TESTS = [
    "/root/repo/docs/bench/bench300-v3.json",
    "/root/autodl-tmp/bench/supp_200.json",
    "/root/autodl-tmp/bench/tool_100.json",
]

ARM_TAGS = {
    "arm_dom": ("id_regs", "ind_lang", "bidding_engineering", "audit_compliance",
                "company_policy", "customs_trade", "nickel_smelting", "xiangyu",
                "contract", "office", "gb_catalog"),
    "arm_core": ("tool_", "format", "refusal", "honesty", "eq", "creative",
                 "kb_baike", "baike_", "wikidata_qa", "k12", "psych", "tsinghua"),
    "arm_code": ("code", "debug", "tool_", "format"),
}
CAP = 28_000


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


def is_leak(prompt: str, answer: str, tests: list[str], test_grams: list[set]) -> bool:
    p, a = norm(prompt), norm(answer)
    for t, tg in zip(tests, test_grams):
        if not t:
            continue
        if t in p or p in t or (len(p) >= 18 and p[:18] == t[:18]):
            return True
        if t in a:                      # 答案里整句引用题面
            return True
        g = grams(p)
        if g and len(g & tg) / len(g) >= 0.6:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    rnd = random.Random(20261113)

    tests = load_tests()
    test_grams = [grams(t) for t in tests]
    print(f"测试题 {len(tests)} 条（bench300 + supp200 + tool100）")

    rows = json.load(io.open(SRC, encoding="utf-8"))["sft"]
    print(f"源 SFT {len(rows):,} 条")

    by_arm = {k: [] for k in ARM_TAGS}
    seen = set()
    leak_dropped = 0
    for r in rows:
        tag = str(r.get("tag", ""))
        arm = None
        for name, prefixes in ARM_TAGS.items():
            if any(tag.startswith(p) for p in prefixes):
                arm = name
                break
        if arm is None:
            continue
        k = (norm(r.get("prompt", ""))[:120], norm(r.get("answer", ""))[:120])
        if k in seen:
            continue
        seen.add(k)
        if is_leak(str(r.get("prompt", "")), str(r.get("answer", "")), tests, test_grams):
            leak_dropped += 1
            continue
        by_arm[arm].append(r)

    print(f"泄漏剔除 {leak_dropped} 条")
    os.makedirs(OUTDIR, exist_ok=True)
    man = {}
    for arm, rs in by_arm.items():
        rnd.shuffle(rs)
        rs = rs[:CAP]
        tags = collections.Counter(r.get("tag", "?") for r in rs)
        print(f"\n{arm}: {len(rs):,} 条 · top {tags.most_common(5)}")
        man[arm] = {"n": len(rs), "tags": dict(tags.most_common(12))}
        if a.apply:
            json.dump({"sft": rs}, io.open(os.path.join(OUTDIR, f"{arm}.json"), "w",
                                          encoding="utf-8"), ensure_ascii=False)
            print(f"  已写 {os.path.join(OUTDIR, arm + '.json')}")
    man["leak_dropped"] = leak_dropped
    man["tests"] = len(tests)
    if a.apply:
        json.dump(man, io.open(os.path.join(OUTDIR, "manifest.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    else:
        print("\n（dry-run）")


if __name__ == "__main__":
    main()
