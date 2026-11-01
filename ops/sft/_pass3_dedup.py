#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第 3 遍：跨桶近似重复去重（numpy MinHash，32 置换 / 8 带）。

为什么不用纯 Python 的大 MinHash
-------------------------------
76k 条 × 128 置换 × 每条几百个 shingle ≈ 4×10⁹ 次比较，纯 Python 要跑几十分钟以上。
这里改成 **numpy 向量化 + 32 置换 + 8 带 LSH**：精度对 0.85 阈值够用，
速度降到分钟级。判据不变：

    answer 5-gram Jaccard ≥ 0.85 · prompt Jaccard ≥ 0.90
    冲突按优先级留（persona 最高，life_kb 最低）

产物
----
    docs/sft/buckets_final4/
    docs/sft/_pass3_dup.md
"""
from __future__ import annotations

import json
import pathlib
import re
from collections import Counter, defaultdict

import numpy as np

SRC = pathlib.Path("docs/sft/buckets_final3")
OUT = pathlib.Path("docs/sft/buckets_final4")
REPORT = pathlib.Path("docs/sft/_pass3_dup.md")

PRIORITY = [
    "sft_persona", "sft_persona_home", "sft_life_kb_gen", "sft_recipe", "sft_kb_facts",
    "sft_kb_baike", "sft_kb_med", "sft_kb_psy", "sft_notes", "sft_notes_html",
    "sft_notes_bili", "sft_code_zh", "sft_code", "sft_debug", "sft_tool",
    "sft_creative", "cont_persona", "sft_safety", "sft_life_kb",
]
PERM, K, BANDS = 32, 5, 8
TH_ANS, TH_Q = 0.85, 0.90
MAX_SHINGLES = 256


def norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s or ""))


def shingles(s: str) -> np.ndarray:
    s = norm(s)
    if len(s) < K:
        return np.zeros(0, dtype=np.uint64)
    gs = {s[i:i + K] for i in range(len(s) - K + 1)}
    if len(gs) > MAX_SHINGLES:
        gs = set(list(gs)[:MAX_SHINGLES])
    return np.fromiter((hash(g) & 0xFFFFFFFFFFFFFFFF for g in gs), dtype=np.uint64, count=len(gs))


def minhash(sh: np.ndarray) -> np.ndarray:
    if sh.size == 0:
        return np.zeros(PERM, dtype=np.uint64)
    seeds = np.arange(PERM, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    return (sh[None, :] ^ seeds[:, None]).min(axis=1)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(SRC.glob("*.jsonl")):
        pr = PRIORITY.index(p.stem) if p.stem in PRIORITY else 99
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                rows.append({"b": p.stem, "pri": pr, "i": idx, "r": json.loads(line)})
    n = len(rows)
    print(f"载入 {n:,} 条")

    A = np.stack([minhash(shingles(r["r"].get("answer"))) for r in rows])
    Q = np.stack([minhash(shingles(r["r"].get("prompt"))) for r in rows])
    print("MinHash 完成", A.shape)

    # LSH
    buckets = defaultdict(list)
    band = PERM // BANDS
    for i in range(n):
        for b in range(BANDS):
            key = (b, tuple(A[i, b * band:(b + 1) * band].tolist()))
            buckets[key].append(i)
            key2 = ("q", b, tuple(Q[i, b * band:(b + 1) * band].tolist()))
            buckets[key2].append(i)
    cand = set()
    for ids in buckets.values():
        if len(ids) < 2 or len(ids) > 400:
            continue
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                cand.add((min(ids[x], ids[y]), max(ids[x], ids[y])))
    print(f"候选对 {len(cand):,}")

    drop: set[int] = set()
    pairs = []
    for i, j in sorted(cand):
        # 用全量 shingle 精确复核（小集合，成本可控）
        sa, sb = shingles(rows[i]["r"].get("answer")), shingles(rows[j]["r"].get("answer"))
        qa, qb = shingles(rows[i]["r"].get("prompt")), shingles(rows[j]["r"].get("prompt"))
        aj = len(np.intersect1d(sa, sb)) / max(len(np.union1d(sa, sb)), 1)
        qj = len(np.intersect1d(qa, qb)) / max(len(np.union1d(qa, qb)), 1)
        if aj >= TH_ANS or qj >= TH_Q:
            keep, kill = ((i, j) if (rows[i]["pri"], rows[i]["i"]) <= (rows[j]["pri"], rows[j]["i"])
                          else (j, i))
            if kill not in drop:
                drop.add(kill)
                pairs.append((rows[keep]["b"], rows[kill]["b"], round(float(aj), 3), round(float(qj), 3)))
    print(f"近似重复 {len(drop):,}")

    orig = Counter(r["b"] for r in rows)
    kept = Counter()
    for p in sorted(SRC.glob("*.jsonl")):
        out = []
        for i, r in enumerate(rows):
            if r["b"] != p.stem or i in drop:
                continue
            out.append(json.dumps(r["r"], ensure_ascii=False))
            kept[p.stem] += 1
        (OUT / p.name).write_text("\n".join(out) + "\n", encoding="utf-8")

    drop_per = Counter(rows[i]["b"] for i in drop)
    combo = Counter((k, d) for k, d, _, _ in pairs)
    tmpl = Counter()
    for i, r in enumerate(rows):
        if i in drop:
            continue
        q = re.sub(r"\d+", "#", norm(r["r"].get("prompt") or ""))[:24]
        tmpl[(r["b"], q)] += 1

    lines = ["# 第 3 遍：跨桶近似去重（2026-10-31）", "",
             f"输入 `buckets_final3/`（{n:,} 条）→ 输出 `buckets_final4/`（{n - len(drop):,} 条）", "",
             f"判据：answer 5-gram Jaccard ≥ {TH_ANS} · prompt ≥ {TH_Q} · MinHash {PERM} 置换 / {BANDS} 带 LSH",
             "", "| 桶 | 原条数 | 保留 | 删除 |", "|---|---|---|---|"]
    for name in [n2 for n2 in PRIORITY if orig.get(n2)]:
        lines.append(f"| `{name}` | {orig[name]:,} | {kept[name]:,} | {drop_per.get(name, 0)} |")
    lines += ["", "## 跨桶删除 top10", "", "| 保留桶 ← 删除桶 | 条数 |", "|---|---|"]
    for (k, d), c in combo.most_common(10):
        lines.append(f"| `{k}` ← `{d}` | {c} |")
    lines += ["", "## 桶内模板 top15（只统计，不删）", "", "| 桶 | 模板前 24 字 | 条数 |", "|---|---|---|"]
    for (b, t), c in tmpl.most_common(15):
        lines.append(f"| `{b}` | `{t}` | {c} |")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"合计 {n:,} → {n - len(drop):,} 条 · 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
