# -*- coding: utf-8 -*-
"""A/B 里的 A 版（"量版"）：v3 全量，只把医疗砍到 20,000（2026-11-12）

用户口径：
  · 我们不是医疗垂直模型，115 万条里医疗太多 → 砍到 **20,000**，省下的配额换别的
  · A 版仍要"量大"，所以**不做** B 那些激进裁剪（law/baike/novel 都不动）
  · A 版也要并入 API 新数据：专业版拿专业域，通用版拿技术/知识域

产物：
  /root/autodl-tmp/sft/sft_pro_A.json
  /root/autodl-tmp/sft/sft_general_A.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import io
import json
import os
import random
import re

V3 = {"pro": "/root/autodl-tmp/sft/sft_pro_v3.json",
      "gen": "/root/autodl-tmp/sft/sft_general_v3.json"}
OUT = {"pro": "/root/autodl-tmp/sft/sft_pro_A.json",
       "gen": "/root/autodl-tmp/sft/sft_general_A.json"}
API_DIR = "/root/autodl-tmp/sft/api_gen"
MED_TAGS = ("medical", "medical_qa", "kb_med")
PRO_ONLY = ("xiangyu", "id_regs", "company_policy")
ID_WORDS = re.compile(r"\b(yang|dan|untuk|dengan|tidak|adalah|pada|dari|dalam|akan|telah)\b", re.I)


def key_of(r):
    return hashlib.sha1(("".join(str(r.get("prompt", "")).split()) + "\x00" +
                         "".join(str(r.get("answer", "")).split())[:400]).encode()).hexdigest()


def load(p):
    d = json.load(io.open(p, encoding="utf-8"))
    return d["sft"] if isinstance(d, dict) and "sft" in d else d


def load_api():
    rows, per = [], {}
    for p in sorted(glob.glob(os.path.join(API_DIR, "*.jsonl"))):
        n0 = len(rows)
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("prompt") and r.get("answer"):
                rows.append({"prompt": r["prompt"], "answer": r["answer"],
                             "tag": r.get("tag") or os.path.basename(p)[:-6]})
        per[os.path.basename(p)[:-6]] = len(rows) - n0
    return rows, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--med-cap", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=20261112)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    api_rows, per_api = load_api()
    print(f"API 新生成 {len(api_rows):,}：{dict(sorted(per_api.items(), key=lambda kv: -kv[1]))}")

    for key, name in (("pro", "专业版 A"), ("gen", "通用版 A")):
        rows = load(V3[key])
        n0 = len(rows)
        hit = [r for r in rows if str(r.get("tag", "")).startswith(MED_TAGS)]
        if len(hit) > a.med_cap:
            rnd.shuffle(hit)
            drop = set(id(r) for r in hit[a.med_cap:])
            rows = [r for r in rows if id(r) not in drop]
        print(f"\n{name}: {n0:,} → 医疗 {min(len(hit), a.med_cap):,} → {len(rows):,}")
        seen = {key_of(r) for r in rows}
        add = []
        for r in api_rows:
            if key == "gen" and str(r.get("tag", "")).startswith(PRO_ONLY):
                continue
            k = key_of(r)
            if k in seen:
                continue
            seen.add(k)
            add.append(r)
        rows += add
        tags = collections.Counter(r.get("tag", "?") for r in rows)
        print(f"  +API {len(add):,} → {len(rows):,} 条")
        print(f"  top tags: {tags.most_common(8)}")
        if a.apply:
            json.dump({"sft": rows}, io.open(OUT[key], "w", encoding="utf-8"), ensure_ascii=False)
            print(f"  已写 → {OUT[key]}")
    if not a.apply:
        print("\n（dry-run）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
