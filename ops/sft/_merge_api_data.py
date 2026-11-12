# -*- coding: utf-8 -*-
"""把「API 生成 / 手工造」的 JSONL 全部并入两版 SFT（2026-11-12）

用户确认：确实用 API 花过钱生成数据（账单 ¥1,563 / 187,040 次请求 / 24.86B token，
11-05 单日 ¥203.37）。而这些产物**大多没进生产 SFT**（生产文件里 logic 只有 60 条、
internal 140、internal_v2 305）。

本脚本把下列文件全部并入 sft_pro_v3 / sft_general_v3：
  logic_cot_zh.jsonl（36 MB，11-05 生成，11,894 条）
  shape_anchor.jsonl（16 MB，11-05 生成，3,285 条）
  cot_zh_business_v1.jsonl（54 MB，11-07）
  longform_v2.jsonl（32 MB）· novel_cont_docx.jsonl · psych.jsonl
  refusal_v2~v5 · oss_safety_2000 · office_*（合同/摘要/翻译/检索/润色）
  contract_sft.jsonl（60 MB）· code_sft.jsonl（33 MB）· internal_v3_376
规则：按 (prompt,answer) 去重；两版都加同样一批；原文件先备份为 .bak-<时间>
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import shutil
import time

TARGETS = ["/root/autodl-tmp/sft/sft_pro_v3.json", "/root/autodl-tmp/sft/sft_general_v3.json"]
SRC_DIR = "/root/autodl-tmp/sft"
FILES = [
    "logic_cot_zh.jsonl", "shape_anchor.jsonl", "cot_zh_business_v1.jsonl",
    "longform_v2.jsonl", "novel_cont_docx.jsonl", "psych.jsonl",
    "refusal_v2.jsonl", "refusal_v3.jsonl", "refusal_v4.jsonl", "refusal_v5.jsonl",
    "oss_safety_2000.jsonl",
    "office_contract_summary_translate_retrieval.jsonl", "office_doc_contract.jsonl",
    "office_doc_polish_revise.jsonl",
    "contract_sft.jsonl", "code_sft.jsonl", "internal_v3_376.jsonl",
]
TAG_OF = {
    "logic_cot_zh.jsonl": "logic_cot_zh",
    "shape_anchor.jsonl": "shape_anchor",
    "cot_zh_business_v1.jsonl": "cot_zh_business",
    "longform_v2.jsonl": "longform",
    "novel_cont_docx.jsonl": "novel_cont",
    "psych.jsonl": "psych",
    "refusal_v2.jsonl": "refusal",
    "refusal_v3.jsonl": "refusal",
    "refusal_v4.jsonl": "refusal",
    "refusal_v5.jsonl": "refusal",
    "oss_safety_2000.jsonl": "safety",
    "office_contract_summary_translate_retrieval.jsonl": "office",
    "office_doc_contract.jsonl": "office",
    "office_doc_polish_revise.jsonl": "office",
    "contract_sft.jsonl": "contract",
    "code_sft.jsonl": "code",
    "internal_v3_376.jsonl": "internal",
}


def key_of(r):
    return hashlib.sha1((str(r.get("prompt", "")) + "\x00" + str(r.get("answer", ""))).encode()).hexdigest()


def read_jsonl(p):
    out = []
    for line in open(p, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        pr = r.get("prompt") or r.get("question") or r.get("q")
        #: oss_safety 用 answer_zh / answer_en；别的文件可能是 response/a
        an = (r.get("answer") or r.get("answer_zh") or r.get("answer_en")
              or r.get("response") or r.get("a"))
        if isinstance(pr, str) and isinstance(an, str) and pr.strip() and an.strip():
            out.append({"prompt": pr.strip(), "answer": an.strip(),
                        "tag": TAG_OF.get(os.path.basename(p), "api_gen")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    rows, per_file = [], {}
    for f in FILES:
        p = os.path.join(SRC_DIR, f)
        if not os.path.isfile(p):
            continue
        rs = read_jsonl(p)
        per_file[f] = len(rs)
        rows.extend(rs)
    print("各文件条数：")
    for f, n in sorted(per_file.items(), key=lambda kv: -kv[1]):
        print(f"  {f:<52}{n:>8,}")
    print(f"合计 {len(rows):,} 条")

    for t in TARGETS:
        if not os.path.isfile(t):
            print(f"⚠️ 缺目标 {t}")
            continue
        data = json.load(open(t, encoding="utf-8"))["sft"]
        have = {key_of(r) for r in data}
        seen, add = set(), []
        for r in rows:
            k = key_of(r)
            if k in have or k in seen:
                continue
            seen.add(k)
            add.append(r)
        out = data + add
        tags = collections.Counter(r.get("tag", "?") for r in out)
        print(f"\n{os.path.basename(t)}: {len(data):,} → {len(out):,}（+{len(add):,}）")
        print(f"  新增 tag: {collections.Counter(r.get('tag') for r in add).most_common(6)}")
        print(f"  top tags: {tags.most_common(6)}")
        if a.apply:
            bak = t + ".bak-" + time.strftime("%Y%m%d-%H%M")
            shutil.copy2(t, bak)
            json.dump({"sft": out}, open(t, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"  已写回（备份 {os.path.basename(bak)}）")
    if not a.apply:
        print("\n（dry-run，未写文件）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
