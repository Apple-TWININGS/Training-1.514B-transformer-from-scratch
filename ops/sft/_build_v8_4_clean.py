# -*- coding: utf-8 -*-
"""v8.4 数据装配（2026-11-22）：**去重、不复制**，把口语/多轮从 0.8% 提到 ~20%

输入（都在 021）：
    /root/autodl-tmp/sft/v8_3.jsonl          320,000（唯一 231,022）
    /root/autodl-tmp/chat_multi/{lccc,naturalconv,oasst1}.jsonl   新抓的多轮对话
    /root/autodl-tmp/scratch_vertical.jsonl  竖式 9,783（本机传上去）
    /root/autodl-tmp/chat_patch.jsonl        短答补课 7,261

规则：
    ① 全量 8-gram 指纹去重（v8.3 内部 27.8% 的重复先清掉）
    ② 组配额：口语/多轮 ≥20%，答卷类（biz/code/know/tool）压到 70% 以内
    ③ 组内不足不复制；超了就按配额随机抽
    ④ 输出 v8_4.jsonl + 打印「建议训练步数」（唯一数据 × 1.2 epoch）
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random

SFT = pathlib.Path("/root/autodl-tmp/sft")
CHAT = pathlib.Path("/root/autodl-tmp/chat_multi")
OUT = SFT / "v8_4.jsonl"

QUOTA = {  # 组 → 目标占比
    "chat": 0.20,      # lccc + naturalconv + oasst1 + open_chat + chat_patch
    "biz": 0.24,       # 业务/行业（答卷腔最重，压一压）
    "know": 0.14,
    "code": 0.10,
    "tool": 0.06,
    "arith": 0.06,     # arith_drill + 竖式
    "safety": 0.04,
    "english": 0.05,
    "other": 0.11,
}

CHAT_TAGS = ("chat_multi", "open_chat", "chat_patch")


def sig(r: dict) -> str:
    s = "".join((str(r.get("prompt") or "") + str(r.get("answer") or "")).split())
    grams = {s[i:i + 8] for i in range(0, max(1, len(s) - 8), 3)}
    h = hashlib.sha1()
    for g in sorted(grams)[:64]:
        h.update(g.encode("utf-8"))
    return h.hexdigest()


def group_of(tag: str) -> str:
    t = tag or ""
    if t.startswith(CHAT_TAGS):
        return "chat"
    if t in ("arith_drill", "arith_vertical"):
        return "arith"
    if t.startswith("api_") or t == "biz" or t.startswith("biz"):
        return "biz"
    if t.startswith("code"):
        return "code"
    if t.startswith("tool"):
        return "tool"
    if t.startswith("english"):
        return "english"
    if t in ("eq_safety", "danger_refuse2", "refusal"):
        return "safety"
    if t.startswith("know"):
        return "know"
    return "other"


def load(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        print(f"  缺 {path}")
        return []
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=280_000)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    seen: set[str] = set()
    stat = collections.Counter()
    buckets: dict[str, list[dict]] = collections.defaultdict(list)

    def absorb(rows: list[dict], label: str, default_tag: str = "") -> None:
        added = dup = 0
        for r in rows:
            if default_tag:
                r.setdefault("tag", default_tag)
            k = sig(r)
            if k in seen:
                dup += 1
                continue
            seen.add(k)
            buckets[group_of(str(r.get("tag") or ""))].append(r)
            added += 1
        print(f"  {label:<28}读 {len(rows):>7,} · 收 {added:>7,} · 重复 {dup:>6,}")
        stat[label] = added

    print("装配：")
    absorb(load(SFT / "v8_3.jsonl"), "v8_3")
    absorb(load(CHAT / "lccc.jsonl"), "lccc")
    absorb(load(CHAT / "naturalconv.jsonl"), "naturalconv")
    absorb(load(CHAT / "oasst1.jsonl"), "oasst1")
    absorb(load(pathlib.Path("/root/autodl-tmp/scratch_vertical.jsonl")), "竖式草稿")
    absorb(load(pathlib.Path("/root/autodl-tmp/chat_patch.jsonl")), "chat_patch")

    total_avail = sum(len(v) for v in buckets.values())
    print(f"\n去重后可用 {total_avail:,} 条；按配额抽到 {a.target:,}：")
    out: list[dict] = []
    for g, share in QUOTA.items():
        pool = buckets.get(g, [])
        need = int(a.target * share)
        if not pool:
            print(f"  {g:<8} 空")
            continue
        take = pool if need >= len(pool) else rnd.sample(pool, need)
        out += take
        print(f"  {g:<8} 可用 {len(pool):>7,} · 取 {len(take):>7,} · 占比 {len(take)/a.target:.1%}")

    #: 配额没占满（某些组不足）就从剩下的补，绝不复制同一条
    chosen = {id(r) for r in out}
    rest = [r for v in buckets.values() for r in v if id(r) not in chosen]
    if len(out) < a.target and rest:
        extra = rnd.sample(rest, min(a.target - len(out), len(rest)))
        out += extra
        print(f"  补齐 {len(extra):,}（不复制）")
    rnd.shuffle(out)

    L = sorted(len(str(r.get("answer") or "")) for r in out)
    med = L[len(L) // 2]
    toks = sum(len(str(r.get("prompt") or r.get("answer") or "")) for r in out) / 1.6
    steps_12 = int(toks * 1.2 / (8 * 1024))
    print(f"\n最终 {len(out):,} 条 · 答案中位 {med} 字 · 估算 {toks/1e6:.0f}M token")
    print(f"建议训练步数（1.2 epoch, batch8×seq1024）= **{steps_12:,}**")

    a.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    print(f"→ {a.out}（{a.out.stat().st_size/1e6:.0f} MB）")


if __name__ == "__main__":
    main()
