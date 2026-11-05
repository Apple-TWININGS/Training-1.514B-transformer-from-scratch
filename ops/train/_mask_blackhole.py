# -*- coding: utf-8 -*-
"""查掩码黑洞：math 桶三个 profile 到底有没有掩码、掩码长度对得上什么。

判定
----
len(mask) ≈ 所有分片篇数之和  -> 全局掩码（应当按分片偏移切片）
len(mask) ≈ 单个分片的篇数    -> 只覆盖一片（套到别的片上是错的）
len(mask) < 某片篇数          -> 该片直接跳过掩码 = 全量注入（真正的黑洞）
没有掩码文件                   -> 全量注入
"""
import json
import pathlib

import numpy as np

MASKS = pathlib.Path("/root/v21/masks")
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
BUCKETS = {"math": ["arxiv_ml", "md_math", "megamath"],
           "cot_math": ["cot_math", "math_numina"]}
PROF_F = pathlib.Path("/root/v21/v21_profiles_v3.json")
prof_tbl = json.loads(PROF_F.read_text(encoding="utf-8"))


def shards_of(p):
    for root in (NEW, V20):
        d = root / p
        if d.is_dir():
            ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > 1 << 20]
            if ss:
                return ss
    return []


def doc_lengths(sh):
    data = np.memmap(sh, dtype=np.uint16, mode="r")
    ends = np.flatnonzero(data == 1)
    starts = np.concatenate(([0], ends[:-1] + 1))
    ln = ends - starts
    ok = ln >= 64
    del data
    return ln[ok]


for bucket, profs in BUCKETS.items():
    print("\n" + "=" * 78)
    print("### 桶 %s" % bucket)
    tot_avail = 0
    for p in profs:
        ss = shards_of(p)
        print("\n-- %s · %d 片" % (p, len(ss)))
        if not ss:
            print("   找不到分片")
            continue
        docs = [doc_lengths(s) for s in ss]
        n_all = sum(len(d) for d in docs)
        tok_all = int(sum(int(d.sum()) for d in docs))
        print("   原始：篇 %d · token %.1fM（%.1fM/片）"
              % (n_all, tok_all / 1e6, tok_all / 1e6 / len(ss)))

        mdir = MASKS / p
        masks = {}
        if mdir.is_dir():
            for f in sorted(mdir.glob("*.npy")):
                m = np.asarray(np.load(f, mmap_mode="r"), dtype=bool)
                masks[f.name] = m
                print("   掩码 %-16s len=%-9d mean=%.4f  %s"
                      % (f.name, len(m), m.mean(),
                         "≈合计篇数" if abs(len(m) - n_all) < n_all * 0.02 else
                         ("≈最大单片 %d" % max(len(d) for d in docs))))
        else:
            print("   掩码目录不存在 → **_load_mask 返回 None → 全量注入_**")

        if not masks:
            avail = tok_all
            print("   ⇒ 可用 %.1fM（无掩码）" % (avail / 1e6))
        else:
            m = None
            for v in masks.values():
                m = v if m is None else (m[:min(len(m), len(v))] & v[:min(len(m), len(v))])
            #: 现行为：每片都用前缀
            keep_pref = 0
            skipped = 0
            for d, sh in zip(docs, ss):
                if len(m) >= len(d):
                    keep_pref += int(d[m[:len(d)]].sum())
                else:
                    keep_pref += int(d.sum())
                    skipped += 1
            #: 正确：按全局偏移
            keep_off, off = 0, 0
            for d in docs:
                if off + len(d) <= len(m):
                    keep_off += int(d[m[off:off + len(d)]].sum())
                else:
                    keep_off += int(d.sum())
                off += len(d)
            print("   现在（每片前缀） %.1fM%s"
                  % (keep_pref / 1e6, "  ⚠️ %d 片被跳过掩码" % skipped if skipped else ""))
            print("   按全局偏移       %.1fM" % (keep_off / 1e6))
            print("   权重表记         %.1fM" % (prof_tbl.get(p, {}).get("masked_tokens", 0) / 1e6))
            avail = keep_pref
        print("   ⇒ 计入桶可用 %.1fM" % (avail / 1e6))
        tot_avail += avail

    q = json.loads(pathlib.Path("/root/v21/v21_quota_ACTIVE.json").read_text(encoding="utf-8"))
    qt = q["by_bucket"].get(bucket, 0)
    print("\n### 桶 %s 合计可用 %.1fM · 配额 %.1fM ⇒ 轮数 %.2f"
          % (bucket, tot_avail / 1e6, qt / 1e6, qt / tot_avail if tot_avail else float("inf")))
