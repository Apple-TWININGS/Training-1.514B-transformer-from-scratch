#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CPT v2 1B pilot mix v3（2026-12-31；加中文通用/行为 replay 的避遗忘版）。

v3 vs v2：按 ``cpt-v2-pilot-mixture-forgetting-prediction-20261231.md`` §4.2：
  推理/数学 25%（new_reasoning 18 + math_extra 7）
  英文      20%（new_english 15 + extra_en 5）
  知识/教育 18%（encyclopedia 13 + subject 3 + edu 1.5 + k12 0.5）
  代码      14%（code_extra 5 + code_clean 9）
  旧 replay 23%（old_wiki 6 + old_core_code 3 + new_zh_clean 6 + new_zh_mnbvc_clean 3
                + misc_behavior 3 + misc_cn_edu 1.5 + replay_en_clean 0.5）
权重直接以 pilot（1B）token 计，合计 1,000,000,000。

**数据可用性修订**（2026-12-31 实测 002）：报告建议的 new_zh（4.5B）与 replay_en（12.5B）
在 002 上是断链（指向已清理的 v8i2_zh_clean / corpus-v21/dl_en），故改用同样来自 base 旧池、
但文件确实存在的切片：
  - new_zh_clean  = corpus-v2-full-v8ianneal-clean/new_zh     （2 shards, 199,907,826 tok）
  - replay_en_clean = corpus-v2-full-v8ianneal-clean/replay_en（2 shards, 199,156,159 tok）
  - misc_behavior = corpus-v2-full-v8ianneal-fixed6/misc_behavior（51 shards, 968,363,750 tok）
  - misc_cn_edu   = corpus-v2-full-v8ianneal-fixed6/misc_cn_edu  （7 shards, 209,469,443 tok）
new_zh_clean 6%（60M）从 200M 池采 ⇒ 0.30 epoch；其余池子足够大，均 1 pass 内。
另按用户提醒加入 mnbvc-clean：new_zh_mnbvc_clean（940M）3%（30M），与 base fixed6 的 new_zh_mnbvc 3.0% 同量；
注：V19 审计曾标 old_mnbvc(~778M) 有 ~30% 软广残留，故仅给小权重并抽样观察。
"""
from __future__ import annotations

import collections
import json
import pathlib
import random
import sys
import time

import numpy as np

B = pathlib.Path("/root/autodl-tmp/corpus-knowledge-cpt")
DST = B / "cpt_v20_1b_pilot_mix_v3"
AUDIT = B / "_audit_v2_20261231.json"
TOKENIZER = "/root/autodl-tmp/tokenizer65k/tokenizer.json"

PROFILES = collections.OrderedDict([
    ("new_reasoning",    dict(bucket="reasoning",  srcs=["cpt_new/reasoning"],                       weight=180_000_000, note="new OpenMathReasoning cot")),
    ("math_extra",       dict(bucket="reasoning",  srcs=["cpt_extra/math"],                          weight=70_000_000,  note="reasoning_bins + new_foreign_math")),
    ("new_english",      dict(bucket="english",    srcs=["cpt_new/english"],                         weight=150_000_000, note="new FineWeb-Edu")),
    ("extra_en",         dict(bucket="english",    srcs=["cpt_extra/general/en"],                    weight=50_000_000,  note="replay_en 100M + new_foreign_en 60M")),
    ("encyclopedia",     dict(bucket="knowledge",  srcs=["cpt_v19/new_encyclopedia"],                weight=130_000_000, note="V19 filtered zhwiki+zh_edu")),
    ("subject",          dict(bucket="knowledge",  srcs=["cpt800m_clean/subject"],                   weight=30_000_000,  note="clean subject QA")),
    ("edu",              dict(bucket="knowledge",  srcs=["cpt800m_clean/edu"],                       weight=15_000_000,  note="clean zh education")),
    ("k12",              dict(bucket="knowledge",  srcs=["cpt800m_clean/k12"],                       weight=5_000_000,   note="clean k12")),
    ("code_extra",       dict(bucket="code",       srcs=["cpt_extra/general/code"],                  weight=50_000_000,  note="go/rust/java/cpp 150M")),
    ("code_clean",       dict(bucket="code",       srcs=["cpt800m_clean/code"],                      weight=90_000_000,  note="new_foreign_code (pool 704.6M)")),
    ("old_wiki",         dict(bucket="replay",     srcs=["cpt_v18_mix/old_wiki"],                    weight=60_000_000,  note="old clean wiki (round2 cleaned)")),
    ("old_core_code",    dict(bucket="replay",     srcs=["cpt_v19/old_core_code"],                   weight=30_000_000,  note="old license/password-masked code")),
    ("new_zh_clean",     dict(bucket="replay",     srcs=["/root/autodl-tmp/corpus-v2-full-v8ianneal-clean/new_zh"],      weight=60_000_000, note="old Chinese web (v8ianneal-clean slice, 200M pool)")),
    ("new_zh_mnbvc_clean", dict(bucket="replay",   srcs=["/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/new_zh_mnbvc_clean"], weight=30_000_000, note="mnbvc-clean Chinese general (940M pool; base fixed6 used new_zh_mnbvc at 3.0%); residual-ad flagged in V19 audit -> kept small")),
    ("misc_behavior",    dict(bucket="replay",     srcs=["/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed6/misc_behavior"], weight=30_000_000, note="old behavior/instr/agent replay (fixed6, 968M pool)")),
    ("misc_cn_edu",      dict(bucket="replay",     srcs=["/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed6/misc_cn_edu"],   weight=15_000_000, note="old Chinese edu/subject/dialogue replay (fixed6, 209M pool)")),
    ("replay_en_clean",  dict(bucket="replay",     srcs=["/root/autodl-tmp/corpus-v2-full-v8ianneal-clean/replay_en"],   weight=5_000_000,  note="old English replay (v8ianneal-clean slice, 199M pool)")),
])

TOTAL_WEIGHT = 1_000_000_000


def src_path(s):
    p = pathlib.Path(s)
    return p if p.is_absolute() else B / p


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
        raise SystemExit(f"{DST} already exists; refusing to overwrite.")
    DST.mkdir(parents=True)
    audit = json.loads(AUDIT.read_text(encoding="utf-8")) if AUDIT.is_file() else None
    profiles = {}
    bucket_w = collections.Counter()
    bucket_tok = collections.Counter()
    total_tokens = 0
    total_weight = 0
    for name, spec in PROFILES.items():
        d = DST / name
        d.mkdir()
        shards = []
        seen = set()
        for src in spec["srcs"]:
            sp = src_path(src)
            fs = sorted(sp.glob("*.bin"))
            if not fs:
                raise SystemExit(f"no *.bin in {sp}")
            for f in fs:
                if f.name in seen:
                    raise SystemExit(f"duplicate shard {f.name} in {name}")
                seen.add(f.name)
                r = f.resolve()
                if not r.exists():
                    raise SystemExit(f"broken source {f} -> {r}")
                link = d / f.name
                link.symlink_to(r)
                if not link.exists():
                    raise SystemExit(f"broken link {link}")
                sz = r.stat().st_size
                if sz % 2:
                    raise SystemExit(f"odd bytes {r}")
                shards.append({"file": f"{name}/{f.name}", "src": str(sp), "tokens": sz // 2})
        train_tokens = sum(s["tokens"] for s in shards)
        w = int(spec["weight"])
        profiles[name] = {"shards": shards, "train_tokens": train_tokens, "sample_weight": w,
                          "note": spec["note"] + f"; bucket={spec['bucket']}", "bucket": spec["bucket"]}
        bucket_w[spec["bucket"]] += w
        bucket_tok[spec["bucket"]] += train_tokens
        total_tokens += train_tokens
        total_weight += w

    manifest = {
        "eos": 1, "vocab_size": 65536, "tokenizer": TOKENIZER,
        "corpus_version": "knowledge-cpt-v20-1b-pilot-v3-20261231",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "profiles": profiles,
        "total_train_tokens": total_tokens,
        "total_sample_weight": total_weight,
        "bucket_weight_pilot": dict(bucket_w),
        "bucket_tokens": dict(bucket_tok),
        "notes": (
            "CPT v2 1B pilot v3（2026-12-31，避遗忘修订；报告 §4.2）：新增中文通用/行为 replay 至 23% "
            "（old_wiki 6 + old_core_code 3 + new_zh_clean 6 + new_zh_mnbvc_clean 3 + misc_behavior 3 + misc_cn_edu 1.5 + replay_en_clean 0.5）；"
            "推理 25 / 英文 20 / 知识 18 / 代码 14。lr 1.5e-5（见 launcher）。"
            "数据修订：报告的 new_zh(4.5B)、replay_en(12.5B) 在 002 是断链，改用有效的 "
            "v8ianneal-clean 切片（new_zh 199.9M / replay_en 199.2M）与 fixed6 的 misc_behavior(968M)/misc_cn_edu(209M)。"
            "所有源只软链，不复制不删除；v1/v2 目录保留。"
        ),
    }
    (DST / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # EOS QA: 复用 audit（旧 12 个 profile）；新的 4 个 replay 现扫（共 ~1.6B token）
    qa = {"profiles": {}, "weights_ok": (total_weight == TOTAL_WEIGHT), "total_sample_weight": total_weight}
    for name, p in profiles.items():
        if audit and name in audit.get("agg", {}):
            a = audit["agg"][name]
            st = {"tokens": p["train_tokens"], "shards": a["n_shards"], "eos": a["eos"], "docs": a["docs"],
                  "tail_ok": a["tail_ok"], "start_eos": a["start_eos"], "adj_eos": a["adjacent_eos"],
                  "zero_tokens": a["zero_tokens"], "source": "reused_from_audit_v2_20261231"}
        else:
            files = [DST / s["file"] for s in p["shards"]]
            st = scan_eos(files)
            st["tokens"] = p["train_tokens"]
            st["shards"] = len(files)
            st["adj_eos"] = st.pop("adjacent_eos", 0)
            st["tail_ok"] = sum(1 for f in files if int(np.memmap(f, dtype=np.uint16, mode="r")[-1]) == 1)
            st["start_eos"] = sum(1 for f in files if int(np.memmap(f, dtype=np.uint16, mode="r")[0]) == 1)
            st["source"] = "fresh_scan_v3"
        st["sample_weight"] = p["sample_weight"]
        st["tokens_per_doc"] = round(p["train_tokens"] / max(1, st["eos"]), 1)
        qa["profiles"][name] = st
    (DST / "_qa1_eos.json").write_text(json.dumps(qa, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 抽样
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

    print(json.dumps({"dst": str(DST), "profiles": len(profiles),
                      "shards": sum(len(p["shards"]) for p in profiles.values()),
                      "total_train_tokens": total_tokens, "total_sample_weight": total_weight,
                      "bucket_weight_pilot": dict(bucket_w),
                      "bucket_weights_pct": {k: round(100 * v / total_weight, 1) for k, v in bucket_w.items()}},
                     ensure_ascii=False, indent=1))
    for name, p in profiles.items():
        print(f"  {name:16s} shards={len(p['shards']):2d} pool={p['train_tokens']:>13,} weight={p['sample_weight']:>12,} ({100*p['sample_weight']/total_weight:4.1f}%)")


if __name__ == "__main__":
    main()
