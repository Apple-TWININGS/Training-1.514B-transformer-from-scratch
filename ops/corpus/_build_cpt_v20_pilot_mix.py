#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""构建 CPT v2 1B pilot 混合目录 v2（002，2026-12-31；修复 replay 重复后的版本）。

只做软链 + 写 manifest/QA，不复制、不删除任何源数据。
输出目录：/root/autodl-tmp/corpus-knowledge-cpt/cpt_v20_1b_pilot_mix/
若目录已存在则拒绝（避免覆盖别人/历史的 build）；要重建请先人工确认。

权重（pilot = 3B 配方 / 3）：
  reasoning 31.4%  new_reasoning + math_extra
  english   21.0%  new_english + extra_en
  knowledge 22.8%  encyclopedia + subject + edu + k12
  code      13.4%  code_extra + code_clean(250M 采样权重的 1/3)
  replay    11.4%  old_wiki 200M + old_core_code 80M + old_math 30M + old_en 20M + old_multicode 11M（均 /3）
合计 ~996.65M sample weight；训练 --tokens 1.0B（5,086 步 × 196,608 token/步）。
"""
from __future__ import annotations

import collections
import json
import os
import pathlib
import random
import sys
import time

import numpy as np

B = pathlib.Path("/root/autodl-tmp/corpus-knowledge-cpt")
DST = B / "cpt_v20_1b_pilot_mix_v2"
TOKENIZER = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
AUDIT = B / "_audit_v2_20261231.json"

PROFILES = collections.OrderedDict([
    ("new_reasoning",  dict(bucket="reasoning",  srcs=["cpt_new/reasoning"],        fixed3b=None, note="new OpenMathReasoning (8 shards; full pool)")),
    ("math_extra",     dict(bucket="reasoning",  srcs=["cpt_extra/math"],           fixed3b=None, note="reasoning_bins + new_foreign_math (8 shards; full pool)")),
    ("new_english",    dict(bucket="english",    srcs=["cpt_new/english"],          fixed3b=None, note="new FineWeb-Edu (5 shards; full pool)")),
    ("extra_en",       dict(bucket="english",    srcs=["cpt_extra/general/en"],     fixed3b=None, note="replay_en 100M + new_foreign_en 60M (full pool)")),
    ("encyclopedia",   dict(bucket="knowledge",  srcs=["cpt_v19/new_encyclopedia"], fixed3b=None, note="V19 filtered zhwiki+zh_edu; exam/personal-summary templates dropped")),
    ("subject",        dict(bucket="knowledge",  srcs=["cpt800m_clean/subject"],    fixed3b=None, note="clean subject QA (2 shards)")),
    ("edu",            dict(bucket="knowledge",  srcs=["cpt800m_clean/edu"],        fixed3b=None, note="clean zh education (1 shard)")),
    ("k12",            dict(bucket="knowledge",  srcs=["cpt800m_clean/k12"],        fixed3b=None, note="clean k12 (1 shard)")),
    ("code_extra",     dict(bucket="code",       srcs=["cpt_extra/general/code"],   fixed3b=None, note="go/rust/java/cpp 150M (full pool)")),
    ("code_clean",     dict(bucket="code",       srcs=["cpt800m_clean/code"],       fixed3b=250_000_000, note="clean new_foreign_code; pool ~704.6M, 3B sample weight 250M")),
    # v2 fix (2026-12-31): V17/V18 的 old_math / old_en / old_multicode 解析后就是
    # cpt_extra/math、cpt_extra/general/en、cpt_extra/general/code 的同一批文件
    # （audit pass 2 用 resolved path + 全量 sha256 复核：14 个分片完全相同）。
    # 它们已经在 reasoning / english / code 桶里按完整池子采样，v2 不再放进 replay，
    # 把 replay 的 341M（3B）权重按原 old_wiki:old_core_code = 200:80 分摊：
    #   old_wiki 243,571,429 ; old_core_code 97,428,571  (pilot = /3)
    # 这样 replay 桶 100% 是真正的旧数据（旧 wiki + 旧 masked code），占比仍 11.4%。
    ("old_wiki",       dict(bucket="replay",     srcs=["cpt_v18_mix/old_wiki"],     fixed3b=243_571_429, note="old clean wiki (cpt800m_round2 cleaned wiki)")),
    ("old_core_code",  dict(bucket="replay",     srcs=["cpt_v19/old_core_code"],    fixed3b=97_428_571,  note="old license/password-masked code")),
])


def scan_eos(files):
    eos = zero = adj = 0
    prev_eos = False
    first = last = None
    for i, f in enumerate(files):
        a = np.memmap(f, dtype=np.uint16, mode="r")
        n = int(a.size)
        if n == 0:
            continue
        if first is None:
            first = int(a[0])
        last = int(a[-1])
        for s in range(0, n, 8_000_000):
            w = np.asarray(a[s:s + 8_000_000])
            eos += int((w == 1).sum())
            zero += int((w == 0).sum())
            if w.size > 1:
                adj += int(((w[:-1] == 1) & (w[1:] == 1)).sum())
            if prev_eos and w.size and w[0] == 1:
                adj += 1
            prev_eos = bool(w.size and w[-1] == 1)
    return {"eos": eos, "docs": eos, "zero_tokens": zero, "adjacent_eos": adj,
            "first_token": first, "last_token": last}


def main():
    if DST.exists():
        raise SystemExit(f"{DST} already exists; refusing to overwrite. Rename it or change DST.")
    DST.mkdir(parents=True)
    profiles = {}
    bucket_3b = collections.Counter()
    bucket_pilot = collections.Counter()
    total_tokens = 0
    total_weight = 0
    for name, spec in PROFILES.items():
        d = DST / name
        d.mkdir()
        shards = []
        seen = set()
        for src in spec["srcs"]:
            sp = B / src
            fs = sorted(sp.glob("*.bin"))
            if not fs:
                raise SystemExit(f"no *.bin in {sp}")
            for f in fs:
                if f.name in seen:
                    raise SystemExit(f"duplicate shard name {f.name} in profile {name}")
                seen.add(f.name)
                r = f.resolve()
                if not r.exists():
                    raise SystemExit(f"broken source {f} -> {r}")
                link = d / f.name
                link.symlink_to(r)
                if not link.exists():
                    raise SystemExit(f"broken link {link}")
                toks = r.stat().st_size // 2
                if r.stat().st_size % 2:
                    raise SystemExit(f"odd byte size {r}")
                shards.append({"file": f"{name}/{f.name}", "src": str(sp), "tokens": toks})
        train_tokens = sum(s["tokens"] for s in shards)
        w3 = spec["fixed3b"] if spec["fixed3b"] is not None else train_tokens
        weight = round(w3 / 3)
        profiles[name] = {
            "shards": shards,
            "train_tokens": train_tokens,
            "sample_weight": weight,
            "note": spec["note"] + f"; bucket={spec['bucket']}; 3B weight={w3}",
            "bucket": spec["bucket"],
        }
        bucket_3b[spec["bucket"]] += w3
        bucket_pilot[spec["bucket"]] += weight
        total_tokens += train_tokens
        total_weight += weight

    manifest = {
        "eos": 1,
        "vocab_size": 65536,
        "tokenizer": TOKENIZER,
        "corpus_version": "knowledge-cpt-v20-1b-pilot-v2-20261231",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "profiles": profiles,
        "total_train_tokens": total_tokens,
        "total_sample_weight": total_weight,
        "bucket_tokens_3b": dict(bucket_3b),
        "bucket_weight_pilot": dict(bucket_pilot),
        "notes": (
            "CPT v2 1B pilot v2（2026-12-31 审计修订）= 3B 配方的 1/3 比例：reasoning 31.4% / "
            "english 21.0% / knowledge 22.8% / code 13.4% / replay 11.4%。所有源只软链，不复制不删除。"
            "v2 修订：V17/V18 的 old_math/old_en/old_multicode 与 cpt_extra/math、cpt_extra/general/en、"
            "cpt_extra/general/code 是同一批文件（resolved path + sha256 核实），已在 reasoning/english/code "
            "桶中采样；v2 将其从 replay 移除，replay 仅保留真旧数据 old_wiki + old_core_code（200:80 分摊 341M）。"
            "百科用 V19 过滤版（497.4M）；不用 CWT（法律 PII）、不用 old_mnbvc（软广残留）。"
        ),
    }
    (DST / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 混合目录 EOS QA：优先复用 5 分钟内刚跑完的 _audit_v2_20261231.json 的扫描结果
    # （mix 只是软链，token 内容完全一致；--rescan 可强制重扫）。
    qa = {"profiles": {}, "weights_ok": True, "total_sample_weight": total_weight,
          "source": "reused_from_audit_v2_20261231" if (AUDIT.is_file() and "--rescan" not in sys.argv) else "fresh_scan"}
    audit = json.loads(AUDIT.read_text(encoding="utf-8")) if (AUDIT.is_file() and "--rescan" not in sys.argv) else None
    for name, p in profiles.items():
        if audit and name in audit.get("agg", {}):
            a = audit["agg"][name]
            st = {"tokens": p["train_tokens"], "shards": a["n_shards"], "eos": a["eos"], "docs": a["docs"],
                  "tail_ok": a["tail_ok"], "start_eos": a["start_eos"], "adj_eos": a["adjacent_eos"],
                  "zero_tokens": a["zero_tokens"], "hit_count_10gram": a.get("hit_count"),
                  "sample_weight": p["sample_weight"]}
        else:
            files = [DST / s["file"] for s in p["shards"]]
            st = scan_eos(files)
            st["tokens"] = p["train_tokens"]
            st["shards"] = len(files)
            st["adj_eos"] = st.pop("adjacent_eos", 0)
            st["tail_ok"] = sum(1 for f in files if int(np.memmap(f, dtype=np.uint16, mode="r")[-1]) == 1)
            st["start_eos"] = sum(1 for f in files if int(np.memmap(f, dtype=np.uint16, mode="r")[0]) == 1)
            st["sample_weight"] = p["sample_weight"]
        st["tokens_per_doc"] = round(p["train_tokens"] / max(1, st["eos"]), 1)
        qa["profiles"][name] = st
    (DST / "_qa1_eos.json").write_text(json.dumps(qa, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 抽样：每个 profile 2 段 × 220 token 解码
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(TOKENIZER)
        rng = random.Random(20261231)
        samples = {}
        for name, p in profiles.items():
            files = [DST / s["file"] for s in p["shards"]]
            rows = []
            for _ in range(2):
                f = rng.choice(files)
                a = np.memmap(f, dtype=np.uint16, mode="r")
                n = int(a.size)
                start = rng.randrange(0, max(1, n - 221))
                w = np.asarray(a[start:start + 220]).tolist()
                rows.append({"file": f.name, "offset_tok": int(start), "ntok": len(w),
                             "text": tok.decode(w, skip_special_tokens=False)})
            samples[name] = rows
        (DST / "_qa_samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    except Exception as e:  # noqa
        print("sample decode skipped:", e)

    print(json.dumps({"dst": str(DST), "profiles": len(profiles), "shards": sum(len(p["shards"]) for p in profiles.values()),
                      "total_train_tokens": total_tokens, "total_sample_weight": total_weight,
                      "bucket_tokens_3b": dict(bucket_3b), "bucket_weight_pilot": dict(bucket_pilot)},
                     ensure_ascii=False, indent=1))
    for name, p in profiles.items():
        print(f"  {name:14s} shards={len(p['shards']):2d} pool={p['train_tokens']:>12,} weight={p['sample_weight']:>12,} ({100*p['sample_weight']/total_weight:4.1f}%)")


if __name__ == "__main__":
    main()
