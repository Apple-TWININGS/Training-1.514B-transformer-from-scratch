# -*- coding: utf-8 -*-
"""四个 SFT 版本的最终整形（2026-11-12 20:00）

在 `_build_v5.py` / `_build_ab_a.py` 之后跑，做四件事：
  1. **小说去重**：`novel_persona` 按 prompt 去重（同题多答只留最长的一条）
  2. **专业版小说砍到 5,000**
  3. **通用版剔除印尼语**（tag id_regs + 正文印尼语特征词 + 印尼法规关键词）
  4. **并入本地新素材**：CPA 复习笔记 / 管综 199 / 天文 / 量化（_bundle_extra.jsonl.gz）

产物：原地覆盖 4 个文件，留 .bak
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import json
import os
import random
import re
import shutil
import time

FILES = {
    "A_pro": "/root/autodl-tmp/sft/sft_pro_A.json",
    "A_gen": "/root/autodl-tmp/sft/sft_general_A.json",
    "B_pro": "/root/autodl-tmp/sft/sft_pro_v5.json",
    "B_gen": "/root/autodl-tmp/sft/sft_general_v5.json",
}
EXTRA = "/root/autodl-tmp/sft/_bundle_extra.jsonl.gz"
PRO_NOVEL_CAP = 5_000
GEN_NOVEL_CAP = 60_000

ID_WORDS = re.compile(r"\b(yang|dan|untuk|dengan|tidak|adalah|pada|dari|dalam|akan|telah)\b", re.I)
ID_TERMS = re.compile(r"(印尼|印度尼西亚|Indonesia|PMK\s?\d|PPh|PPN|Kemenkeu|OSS\s?系统|BPJS)", re.I)


def norm_key(r):
    return re.sub(r"\s+", "", str(r.get("prompt", "")))[:160]


def load_extra():
    rows = []
    if not os.path.isfile(EXTRA):
        return rows
    with gzip.open(EXTRA, "rt", encoding="utf-8") as f:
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
    return rows


def is_indonesian(r):
    tg = str(r.get("tag", ""))
    if tg.startswith("id_regs"):
        return True
    txt = str(r.get("prompt", "")) + " " + str(r.get("answer", ""))[:600]
    if ID_TERMS.search(txt):
        return True
    return len(ID_WORDS.findall(txt)) >= 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--seed", type=int, default=20261112)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    extra = load_extra()
    print(f"本地新素材 {len(extra):,} 条："
          f"{dict(collections.Counter(r.get('tag') for r in extra))}")

    for key, path in FILES.items():
        if not os.path.isfile(path):
            print(f"⚠️ 缺 {path}")
            continue
        rows = json.load(io.open(path, encoding="utf-8"))["sft"]
        n0 = len(rows)

        #: ① 小说按 prompt 去重（同题保留最长答案）
        novel = [r for r in rows if str(r.get("tag", "")) == "novel_persona"]
        best = {}
        for r in novel:
            k = norm_key(r)
            if k not in best or len(str(r.get("answer", ""))) > len(str(best[k].get("answer", ""))):
                best[k] = r
        novel_ids = {id(r) for r in novel}
        keep_novel = list(best.values())
        dropped = len(novel) - len(keep_novel)
        rows = [r for r in rows if id(r) not in novel_ids] + keep_novel
        n1 = len(rows)

        #: ② 小说上限
        cap = PRO_NOVEL_CAP if key.endswith("pro") else GEN_NOVEL_CAP
        if len(keep_novel) > cap:
            rnd.shuffle(keep_novel)
            cut = set(id(r) for r in keep_novel[cap:])
            rows = [r for r in rows if id(r) not in cut]
        n2 = len(rows)

        #: ③ 通用版剔印尼
        dropped_id = 0
        if key.endswith("gen"):
            before = len(rows)
            rows = [r for r in rows if not is_indonesian(r)]
            dropped_id = before - len(rows)
        n3 = len(rows)

        #: ④ 并入本地新素材（去重）
        have = {norm_key(r) for r in rows}
        add = []
        for r in extra:
            k = norm_key(r)
            if k in have:
                continue
            have.add(k)
            add.append(r)
        rows += add
        n4 = len(rows)

        print(f"\n{key}: {n0:,} → 小说去重 -{dropped} → {n1:,} → 小说上限 {n2:,}"
              f" → 剔印尼 -{dropped_id} → {n3:,} → +本地素材 {len(add):,} → {n4:,}")
        tags = collections.Counter(r.get("tag", "?") for r in rows)
        print(f"  novel_persona {tags.get('novel_persona', 0):,} · "
              f"cpa {tags.get('cpa', 0):,} · management {tags.get('management', 0):,} · "
              f"quant {tags.get('quant', 0):,} · astronomy {tags.get('astronomy', 0):,}")
        if a.apply:
            shutil.copy2(path, path + ".bak-" + time.strftime("%Y%m%d-%H%M"))
            json.dump({"sft": rows}, io.open(path, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"  已写 {path}")
    if not a.apply:
        print("\n（dry-run）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
