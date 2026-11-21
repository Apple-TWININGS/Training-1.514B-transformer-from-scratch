# -*- coding: utf-8 -*-
"""v8.3：去重 + 30 万配额 + 算术错题本 + 开放对话（2026-11-21）

流程：v8.1(486k) → 8-gram 去重 → 加 arith(10k)/open_chat(≤6k) → 按类配额抽 30 万
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import random

SRC = pathlib.Path("/root/autodl-tmp/sft/v8_1.jsonl")
ARITH = pathlib.Path("/root/repo/docs/sft/arith_drill.jsonl")
OPEN = pathlib.Path("/root/open_chat.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_3.jsonl")
TOTAL = 300_000

QUOTA = {  # 类 → 占比
    "biz": 0.30, "code": 0.15, "tool": 0.12, "know": 0.10, "safety": 0.06,
    "english": 0.06, "arith": 0.033, "open_chat": 0.02, "verbose": 0.02, "other": 0.137,
}


def group_of(tag: str) -> str:
    t = tag or ""
    if t == "biz" or t.startswith("api_"):
        return "biz"
    if t == "know":
        return "know"
    if t.startswith("code"):
        return "code"
    if t.startswith("tool"):
        return "tool"
    if t in ("eq_safety", "danger_refuse2", "refusal"):
        return "safety"
    if t.startswith("english"):
        return "english"
    if t == "arith_drill":
        return "arith"
    if t == "open_chat":
        return "open_chat"
    if t == "verbose":
        return "verbose"
    return "other"


def sig(r: dict) -> str:
    s = "".join((str(r.get("prompt") or "") + str(r.get("answer") or "")).split())
    grams = {s[i:i + 8] for i in range(0, max(1, len(s) - 8), 3)}
    h = hashlib.sha1()
    for g in sorted(grams)[:64]:
        h.update(g.encode("utf-8"))
    return h.hexdigest()


def main() -> None:
    buckets = collections.defaultdict(list)
    seen = set()
    dup = 0
    n = 0
    with SRC.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            k = sig(r)
            if k in seen:
                dup += 1
                continue
            seen.add(k)
            buckets[group_of(r.get("tag") or "")].append(r)
    print(f"读入 {n:,} · 去重 {dup:,}（{dup/max(1,n)*100:.1f}%）")

    for p, tag in ((ARITH, "arith_drill"), (OPEN, "open_chat")):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    r["tag"] = tag
                    buckets[group_of(tag)].append(r)
            print(f"并入 {tag}: {len(buckets[group_of(tag)])}")

    rnd = random.Random(20261121)

    #: ① 知识点强化：抽 2,000 条 know，各复制 10 份（共 20,000）
    #: ② 结论先说：答案首句前加「结论：」，保证即使被截断也能答对
    know_pool = buckets.get("know", [])
    boost = []
    if know_pool:
        def lead_with_conclusion(ans: str) -> str:
            ans = ans.strip()
            if ans.startswith("结论"):
                return ans
            m = ans.find("。")
            head = ans[: m + 1] if 0 < m <= 60 else ans[:40]
            return f"结论：{head}\n{ans}"

        pick = rnd.sample(know_pool, min(2000, len(know_pool)))
        for r in pick:
            nr = dict(r)
            nr["answer"] = lead_with_conclusion(str(r.get("answer") or ""))
            nr["tag"] = "know_boost"
            boost += [nr] * 10
        print(f"知识强化：{len(pick)} 条 ×10 = {len(boost):,}")

    out = list(boost)
    for g, share in QUOTA.items():
        pool = buckets.get(g, [])
        need = int(TOTAL * share)
        if not pool:
            print(f"缺组 {g}")
            continue
        if need <= len(pool):
            out += rnd.sample(pool, need)
            print(f"{g:<10} 抽 {need:>7,} / {len(pool):,}")
        else:
            out += rnd.choices(pool, k=need)
            print(f"{g:<10} 补 {need:>7,} / {len(pool):,}（×{need/len(pool):.2f}）")

    rnd.shuffle(out)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    print(f"\n输出 {len(out):,} 行 → {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")


if __name__ == "__main__":
    main()
