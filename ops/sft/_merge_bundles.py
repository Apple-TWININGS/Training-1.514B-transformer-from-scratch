# -*- coding: utf-8 -*-
"""把本机底色包 + 百科/医疗包合并进两版 SFT，**先查重再写入**（2026-11-12）

用户要求：「先确认确实没有，别弄重复」。
做法：每个来源先算出「与目标文件已有的重复数 / 真正新增数」，报出来再写。

输入（盒子上）：
  /root/autodl-tmp/sft/_local_sources_bundle.jsonl.gz   （142,216 条：novel_persona/k12/wikidata/city_bj…）
  /root/autodl-tmp/sft/_bundle_baike_medical_detail.jsonl.gz（300,000 条：baike_qa/medical_qa，详细答案）
目标：
  sft_pro_v3.json · sft_general_v3.json → 写回并留 .bak
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import json
import os
import shutil
import time

TARGETS = ["/root/autodl-tmp/sft/sft_pro_v3.json",
           "/root/autodl-tmp/sft/sft_general_v3.json"]
BUNDLES = ["/root/autodl-tmp/sft/_local_sources_bundle.jsonl.gz",
           "/root/autodl-tmp/sft/_bundle_baike_medical_detail.jsonl.gz",
           "/root/autodl-tmp/sft/_bundle_tsinghua.jsonl.gz"]
#: 注意：_bundle_baike_medical.jsonl.gz 是「答案截断到 100 字」的旧版，
#: 用户要求百科式长句，所以只合并 detail 版，避免同一问题两条不同长度答案。


def key_of(r):
    return hashlib.sha1(
        ("".join(str(r.get("prompt", "")).split()) + "\x00" +
         "".join(str(r.get("answer", "")).split())[:400]).encode()).hexdigest()


def load_bundles(paths):
    rows, per = [], {}
    for p in paths:
        if not os.path.isfile(p):
            continue
        n0 = len(rows)
        op = gzip.open if p.endswith(".gz") else io.open
        with op(p, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("prompt") and r.get("answer"):
                    rows.append(r)
        per[os.path.basename(p)] = len(rows) - n0
    return rows, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    rows, per = load_bundles(BUNDLES)
    print("读入：")
    for k, v in per.items():
        print(f"  {k:<48}{v:>8,}")
    print(f"  合计 {len(rows):,}")

    for t in TARGETS:
        if not os.path.isfile(t):
            print(f"⚠️ 缺 {t}")
            continue
        data = json.load(io.open(t, encoding="utf-8"))["sft"]
        have = {key_of(r) for r in data}
        seen, add, dup_by_tag = set(), [], collections.Counter()
        for r in rows:
            k = key_of(r)
            if k in have or k in seen:
                dup_by_tag[r.get("tag", "?")] += 1
                continue
            seen.add(k)
            add.append(r)
        tag_add = collections.Counter(r.get("tag", "?") for r in add)
        print(f"\n{os.path.basename(t)}: 现有 {len(data):,} 条")
        print(f"  → 已有重复 {sum(dup_by_tag.values()):,} 条（按 tag：{dict(dup_by_tag.most_common(6))}）")
        print(f"  → 真正新增 {len(add):,} 条（{dict(tag_add.most_common(8))}）")
        if a.apply and add:
            bak = t + ".bak-" + time.strftime("%Y%m%d-%H%M")
            shutil.copy2(t, bak)
            out = data + add
            json.dump({"sft": out}, io.open(t, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"  已写回 → {len(out):,} 条（备份 {os.path.basename(bak)}）")
    if not a.apply:
        print("\n（dry-run）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
