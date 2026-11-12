# -*- coding: utf-8 -*-
"""SFT 两版 v3：**不删任何唯一内容**，差异只用「采样权重」表达（2026-11-12）

用户的核心诉求（连问两次）：招投标/金融/审计/医疗/GB标准/数学物理计算机/大模型知识
"都没了？" —— 事实是：唯一内容没丢，是被「限额 + 抽样」压掉了比例。
既然这些内容都花了力气造，正确做法不是删，而是**全留 + 用采样权重表达侧重**。

所以 v3：
  专业版 = 全部唯一内容（含全部法律/医疗/数学/代码/印尼语）
  通用版 = 全部唯一内容 −印尼语
  两版条数几乎相同（仅差印尼语那 4,926 条）
  侧重靠 sft_weights_v3.json 表达：
    专业版：law ×1.0、medical ×1.0、code ×0.3
    通用版：law ×0.25、code ×1.0、tool ×1.5、medical ×0.6
产物：
  /root/autodl-tmp/sft/sft_pro_v3.json
  /root/autodl-tmp/sft/sft_general_v3.json
  /root/autodl-tmp/sft/sft_weights_v3.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re

IND = "/root/autodl-tmp/sft/pair_industrial_fmt_rules_c50k.json"
COD = "/root/autodl-tmp/sft/pair_code_fmt.json"
ADDON = ["/root/autodl-tmp/sft/format_5k.json", "/root/autodl-tmp/sft/honest_6k.json",
         "/root/autodl-tmp/sft/longform_chenshen.jsonl", "/root/autodl-tmp/sft/longform_v1.jsonl",
         "/root/autodl-tmp/sft/s11_creative_eq.jsonl"]
OUT_PRO = "/root/autodl-tmp/sft/sft_pro_v3.json"
OUT_GEN = "/root/autodl-tmp/sft/sft_general_v3.json"
OUT_W = "/root/autodl-tmp/sft/sft_weights_v3.json"

ID_WORDS = re.compile(r"\b(yang|dan|untuk|dengan|tidak|adalah|pada|dari|dalam|akan|telah)\b", re.I)
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<!\d)(?:\+62|0)8\d{7,11}(?!\d)")
PERSON_EN = re.compile(r"\b([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b")

WEIGHTS = {
    "pro": {"law_qa": 1.0, "medical": 1.0, "cot_math": 0.5, "code": 0.3,
            "kb_baike": 1.0, "tool": 0.6, "default": 1.0},
    "general": {"law_qa": 0.25, "medical": 0.6, "cot_math": 1.0, "code": 1.0,
                "kb_baike": 1.0, "tool": 1.5, "default": 1.0},
}


def key_of(r):
    return hashlib.sha1((str(r.get("prompt", "")) + "\x00" + str(r.get("answer", ""))).encode()).hexdigest()


def is_id_lang(r):
    if str(r.get("tag", "")).startswith("id_regs"):
        return True
    return len(ID_WORDS.findall(str(r.get("answer", ""))[:400])) >= 4


def desensitize(r):
    r = dict(r)
    for k in ("prompt", "answer"):
        if k in r:
            s = str(r[k])
            s = EMAIL.sub("[邮箱]", s)
            s = PHONE.sub("[电话]", s)
            s = PERSON_EN.sub(lambda m: m.group(1)[0] + "*** " + m.group(2)[0] + "***", s)
            r[k] = s
    return r


def load(p):
    if p.endswith(".jsonl"):
        out = []
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line:
                r = json.loads(line)
                a = str(r.get("answer", ""))
                tag = r.get("tag") or r.get("kind") or ("novel_cont" if len(a) > 400 else "creative")
                out.append({"prompt": r.get("prompt", ""), "answer": a, "tag": tag})
        return out
    d = json.load(open(p, encoding="utf-8"))
    return d["sft"] if isinstance(d, dict) and "sft" in d else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    rows = []
    for p in [IND, COD] + ADDON:
        if os.path.isfile(p):
            rows.extend(load(p))
    print(f"合并输入 {len(rows):,} 条")

    seen, uniq, dup = set(), [], 0
    for r in rows:
        if not str(r.get("prompt", "")).strip() or not str(r.get("answer", "")).strip():
            continue
        k = key_of(r)
        if k in seen:
            dup += 1
            continue
        seen.add(k)
        uniq.append(r)
    print(f"  去重后 {len(uniq):,}（丢弃重复副本 {dup:,}）")

    #: id_regs 脱敏（保留内容，只打码 PII）
    for i, r in enumerate(uniq):
        if str(r.get("tag", "")).startswith("id_regs"):
            uniq[i] = desensitize(r)

    pro = list(uniq)
    gen = [r for r in uniq if not is_id_lang(r)]
    tags_p = collections.Counter(r.get("tag", "?") for r in pro)
    tags_g = collections.Counter(r.get("tag", "?") for r in gen)
    print(f"\n专业版 {len(pro):,} 条 · 通用版 {len(gen):,} 条（差 {len(pro)-len(gen):,} = 印尼语）")
    for name, tags in (("专业版", tags_p), ("通用版", tags_g)):
        print(f"  {name} top: {tags.most_common(6)}")
        for key in ("law_qa", "medical", "cot_math", "code_impl", "kb_baike"):
            print(f"    {key}: {tags.get(key, 0):,}", end="")
        print()
    print("\n采样权重（训练时按 tag 乘权重）：")
    print(f"  专业版 {WEIGHTS['pro']}")
    print(f"  通用版 {WEIGHTS['general']}")

    if not a.apply:
        print("\n（dry-run，未写文件）")
        return 0
    json.dump({"sft": pro}, open(OUT_PRO, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"sft": gen}, open(OUT_GEN, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(WEIGHTS, open(OUT_W, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n写出：\n  {OUT_PRO}\n  {OUT_GEN}\n  {OUT_W}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
