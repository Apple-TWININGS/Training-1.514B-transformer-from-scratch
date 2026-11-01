#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""出 **30B 配额表**：用去重+质量过滤后的真实可用量重新配平，比例不失衡。

输入
----
* `/root/autodl-tmp/corpus-v20/manifest.json`：profile → train_tokens
* `/root/qfull/<profile>/report.json`：质量扫描的保留统计（取 kept/docs 比例）
* `/root/v21/masks/<profile>/dedup_keep.npy`：近重去重的保留掩码（只有部分桶有）
* `/root/autodl-tmp/corpus-v21/<p>/state.json`：新入库的桶（ind/guten/books_zh/stem）

输出
----
* `/root/v21/v21_quota_30B.json`：每桶目标 token
* 终端打印：桶 · 可用量 · 分配量 · 占比 · 瓶颈标记
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
QFULL = pathlib.Path("/root/qfull")
MASKS = pathlib.Path("/root/v21/masks")
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
OUT = pathlib.Path("/root/v21/v21_quota_30B.json")
TARGET = 30_020_000_000

#: 桶 → profile 列表（与 v21 设计文档一致）
BUCKETS: dict[str, list[str]] = {
    "zh_web": ["skypile_worker", "skypile_019", "zh_extra", "news", "md_news", "forum",
               "ic2_news", "za", "zn"],
    "code": ["code_sc", "code_plus", "md_code", "cpp_plus_dd", "jihu_java", "my_code"],
    "math": ["math_web", "math_plus", "math_numina", "arxiv_ml", "add_1027",
             "math_metaqa", "md_math", "math_instruct", "math_gaokao_stem"],
    "en_other": ["en_dedup", "ml_en", "en_plus3", "camel_astro", "cosmopedia",
                 "guten_books", "guten_phil"],
    "zh_pro": ["md_law", "md_gov", "md_finance", "med", "med2", "my_docs",
               "ml_zh", "ml_doc_zh"],
    "zh_misc": ["ic2_lit", "ic2_film", "ic2_tech"],
    "novel": ["novel"],
    "wiki": ["wiki_zh", "md_wiki", "wiki2"],
    "dialog": ["qa", "dialogue"],
    "books_zh": ["md_book", "public_domain", "books_zh"],
    "ind": ["ind"],
    "stem_text": ["stem_text"],
}


def profile_tokens() -> dict[str, int]:
    man = json.loads((V20 / "manifest.json").read_text(encoding="utf-8"))
    prof = man.get("profiles") or {}
    out = {}
    for k, v in prof.items():
        t = v.get("train_tokens") if isinstance(v, dict) else None
        if t:
            out[k] = int(t)
    for p in NEW.iterdir():
        s = p / "state.json"
        if s.is_file():
            d = json.loads(s.read_text(encoding="utf-8"))
            out[p.name] = int(d.get("tokens") or 0)
    return out


def keep_rate(p: str) -> float:
    """质量保留率 × 去重保留率。"""
    q = 1.0
    rp = QFULL / p / "report.json"
    if rp.is_file():
        try:
            d = json.loads(rp.read_text(encoding="utf-8"))
            docs = d.get("docs") or d.get("total") or 0
            kept = d.get("kept") or d.get("keep") or 0
            if docs and kept:
                q = kept / docs
        except json.JSONDecodeError:
            pass
    d = 1.0
    dp = MASKS / p / "dedup_keep.npy"
    if dp.is_file():
        arr = np.load(dp, mmap_mode="r")
        d = float(arr.mean())
    return max(0.0, min(1.0, q * d))


def main() -> int:
    tok = profile_tokens()
    avail = {p: int(t * keep_rate(p)) for p, t in tok.items()}
    print(f"{'桶':<12}{'可用 token':>14}{'分配':>14}{'占比':>8}  瓶颈")
    plan, scale_note = {}, []
    #: 先按“可用量占全部可用量”的比例分 30B —— 即按比例精简
    total_avail = sum(avail.values())
    for b, profs in BUCKETS.items():
        a = sum(avail.get(p, 0) for p in profs)
        plan[b] = a / total_avail * TARGET
    #: 迭代：某桶分配超过可用量就截断，把余量按比例分给其他桶
    for _ in range(8):
        over = {b: plan[b] - sum(avail.get(p, 0) for p in BUCKETS[b]) for b in plan}
        over = {b: v for b, v in over.items() if v > 0}
        if not over:
            break
        freed = sum(over.values())
        for b in over:
            plan[b] -= over[b]
            scale_note.append(f"{b} 受可用量限制，削减 {over[b] / 1e9:.2f}B")
        rest = [b for b in plan if b not in over]
        base = sum(plan[b] for b in rest)
        for b in rest:
            plan[b] += freed * plan[b] / base
    for b in BUCKETS:
        a = sum(avail.get(p, 0) for p in BUCKETS[b])
        flag = "  ← 卡在可用量" if plan[b] >= a * 0.98 else ""
        print(f"{b:<12}{a / 1e9:>12.2f}B{plan[b] / 1e9:>13.2f}B{plan[b] / TARGET:>8.1%}{flag}")
    print(f"\n合计 {sum(plan.values()) / 1e9:.2f}B · 可用总量 {total_avail / 1e9:.2f}B")
    for n in scale_note:
        print("  " + n)
    OUT.write_text(json.dumps({"target": TARGET, "by_bucket": plan,
                               "available": avail, "note": "去重+质量后的比例配平"},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
