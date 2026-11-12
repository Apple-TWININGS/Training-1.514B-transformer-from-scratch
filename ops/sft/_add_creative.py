# -*- coding: utf-8 -*-
"""把「创作/小说/共情」数据并进两版 SFT（2026-11-12）

背景：用户问「通用版的小说去哪了」——查下来两个大文件里根本没有小说：
  industrial 里 novel=2 条，code 文件里 novel_cont=545 条。
小说的原材料一直躺在别的文件里（longform_*.jsonl / s11_creative_eq.jsonl），
这次把它们并进来。

来源：
  /root/autodl-tmp/sft/pair_novel_v1.json     （905 条，但混着法律咨询，要过滤）
  /root/autodl-tmp/sft/longform_chenshen.jsonl（133 条长叙述）
  /root/autodl-tmp/sft/longform_v1.jsonl      （186 条小说体）
  /root/autodl-tmp/sft/s11_creative_eq.jsonl  （338 条，creative + eq 混合）

规则：
  · 答案长度 < 80 字的不算创作；法律咨询类（含「根据中国法律」等）剔掉
  · 去重（与目标文件已有内容比对）
  · 两版都加同样的一批（创作是通识能力）
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re

TARGETS = ["/root/autodl-tmp/sft/sft_pro_v2.json", "/root/autodl-tmp/sft/sft_general_v2.json"]
SRC_JSON = ["/root/autodl-tmp/sft/pair_novel_v1.json"]
SRC_JSONL = ["/root/autodl-tmp/sft/longform_chenshen.jsonl",
             "/root/autodl-tmp/sft/longform_v1.jsonl",
             "/root/autodl-tmp/sft/s11_creative_eq.jsonl"]
LEGAL = re.compile(r"(根据中国法律|依照.{0,6}法|第[一二三四五六七八九十百]+条|律师|诉讼)")
EQU = re.compile(r"(心疼|抱抱|别急|慢慢来|理解你|我懂|加油)")


def key_of(r):
    return hashlib.sha1((str(r.get("prompt", "")) + "\x00" + str(r.get("answer", ""))).encode()).hexdigest()


def norm(prompt, answer, kind):
    return {"prompt": str(prompt).strip(), "answer": str(answer).strip(), "tag": kind}


def collect():
    rows = []
    for p in SRC_JSON:
        if not os.path.isfile(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        rs = d["sft"] if isinstance(d, dict) and "sft" in d else d
        for r in rs:
            a = str(r.get("answer", ""))
            if len(a) < 80 or LEGAL.search(a):
                continue          #: 905 条里混着法律咨询，剔掉
            rows.append(norm(r.get("prompt", ""), a, "novel_cont"))
    for p in SRC_JSONL:
        if not os.path.isfile(p):
            continue
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            a = str(r.get("answer", ""))
            kind = r.get("kind") or ("creative" if len(a) < 400 else "novel_cont")
            if kind == "eq":
                tag = "eq"
            elif len(a) >= 200:
                tag = "novel_cont"
            else:
                tag = "creative"
            rows.append(norm(r.get("prompt", ""), a, tag))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--seed", type=int, default=20261112)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    extra = collect()
    seen, uniq = set(), []
    for r in extra:
        k = key_of(r)
        if k in seen or not r["prompt"] or not r["answer"]:
            continue
        seen.add(k)
        uniq.append(r)
    kinds = collections.Counter(r["tag"] for r in uniq)
    print(f"新增创作/共情数据：{len(uniq):,} 条 · {dict(kinds)}")

    for path in TARGETS:
        rows = json.load(open(path, encoding="utf-8"))["sft"]
        have = {key_of(r) for r in rows}
        add = [r for r in uniq if key_of(r) not in have]
        out = rows + add
        rnd.shuffle(out)
        tags = collections.Counter(r.get("tag", "?") for r in out)
        print(f"  {os.path.basename(path)}: {len(rows):,} → {len(out):,}（+{len(add):,}）"
              f" · novel {tags.get('novel_cont',0):,} · creative {tags.get('creative',0):,}"
              f" · eq {tags.get('eq',0):,}")
        if a.apply:
            json.dump({"sft": out}, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    if not a.apply:
        print("（dry-run，未写文件）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
