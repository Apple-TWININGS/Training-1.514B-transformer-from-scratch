# -*- coding: utf-8 -*-
"""组装「印尼语 + 风控 + 招投标」专业臂的 SFT 数据（2026-11-13）

背景：arm8 没训过这三块，supp_200 里 印尼语/风控/招投标 三桶各 7 题它基本全错。
本脚本产出一个 ~3 万条的领域 SFT 集，供 `_sft_from_ckpt_051.py` 从 M500L_S16 继续训一个专业臂。

构成（去重、按 tag 记录）：
  id_regs            6,000   印尼法规（中文问答）
  ind_lang           4,000   印尼语问答（印尼语作答）
  bidding_engineering 5,000  招投标
  audit_compliance   8,000   内控/合规/风控（16k 里抽 8k，避免压倒）
  company_policy     4,000   公司制度合同
  customs_trade      1,000   关务贸易（生成中，有多少拿多少）
  nickel_smelting    2,000   镍铁冶炼（业务相关）
输出：/root/autodl-tmp/sft/domain_arm_pro.json（{"sft": [...]}）
"""
from __future__ import annotations

import collections
import io
import json
import os
import random

API = "/root/autodl-tmp/sft/api_gen"
OUT = "/root/autodl-tmp/sft/domain_arm_pro.json"
CAPS = {
    "id_regs": 6000,
    "ind_lang": 4000,
    "bidding_engineering": 5000,
    "audit_compliance": 8000,
    "company_policy": 4000,
    "customs_trade": 1000,
    "nickel_smelting": 2000,
}


def main():
    rnd = random.Random(20261113)
    rows, per = [], {}
    for tag, cap in CAPS.items():
        p = os.path.join(API, f"{tag}.jsonl")
        if not os.path.isfile(p):
            print(f"  ⚠️ 缺 {tag}")
            continue
        items = []
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("prompt") and r.get("answer"):
                items.append({"prompt": r["prompt"], "answer": r["answer"], "tag": tag})
        rnd.shuffle(items)
        take = items[:cap]
        per[tag] = len(take)
        rows.extend(take)

    #: 全局去重
    seen, uniq = set(), []
    for r in rows:
        k = (r["prompt"][:120], r["answer"][:120])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    rnd.shuffle(uniq)

    json.dump({"sft": uniq}, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\n合计 {len(uniq):,} 条 → {OUT}")
    for k, v in per.items():
        print(f"  {k:<22}{v:>7,}")
    print("\ntag 分布:", dict(collections.Counter(r['tag'] for r in uniq)))
    print(f"文件 {os.path.getsize(OUT)/2**20:.1f} MB")
    for r in uniq[:3]:
        print(f"  样例[{r['tag']}] {r['prompt'][:40]} → {r['answer'][:50]}")


if __name__ == "__main__":
    main()
