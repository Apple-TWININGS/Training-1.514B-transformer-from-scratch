# -*- coding: utf-8 -*-
"""检查专业版必须覆盖的领域在 SFT 里的实际条数（2026-11-12）。

领域：印尼法规 / GB标准 / 招投标 / 工程建设 / 审计合规 / 金融财务 / CPA /
      公司制度合同 / 象屿培训内容
两路统计：tag 命中 + prompt/answer 关键词命中（抽样 20 万条控时间）。
"""
import collections
import io
import json
import random
import re
import sys

SFT = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/sft/sft_pro_v3.json"

DOMAINS = {
    "印尼法规": (r"(印尼|印度尼西亚|Indonesia|PMK|Kemenkeu|id_regs|PwC|peraturan)", "id_regs"),
    "GB/行业标准": (r"(GB/?T?\s?\d{3,}|国家标准|行业标准|ISO\s?\d+|标准号)", "biz_notes"),
    "招投标": (r"(招投标|投标|招标|标书|中标|评标|开标)", "biz_notes"),
    "工程建设": (r"(工程建设|施工|监理|造价|竣工验收|工程设备)", "biz_notes"),
    "审计合规": (r"(审计|内审|内控|内部控制|合规)", None),
    "金融财务": (r"(金融|基金|证券|股票|债券|银行|贷款|利率|财务报表|资产负债)", None),
    "税务": (r"(增值税|所得税|发票|税务|纳税|抵扣)", None),
    "CPA": (r"(CPA|注册会计师|审计准则|会计科目|函证)", None),
    "公司制度合同": (r"(公司制度|管理办法|员工手册|合同条款|违约责任|采购合同|劳动合同)", "contract"),
    "象屿培训": (r"(象屿|象屿股份|培训内容)", None),
}


def main():
    rows = json.load(io.open(SFT, encoding="utf-8"))["sft"]
    print(f"{SFT.split('/')[-1]}: {len(rows):,} 条\n")
    rnd = random.Random(0)
    sample = rows if len(rows) <= 200_000 else rnd.sample(rows, 200_000)
    print(f"{'领域':<12}{'关键词命中(抽样)':>16}{'按比例推算':>12}{'tag 命中':>10}")
    for name, (pat, tag) in DOMAINS.items():
        rx = re.compile(pat, re.I)
        hit = sum(1 for r in sample
                  if rx.search(str(r.get("prompt", "")) + " " + str(r.get("answer", ""))[:300]))
        est = int(hit * len(rows) / max(1, len(sample)))
        tag_hit = 0
        if tag:
            tag_hit = sum(1 for r in rows if str(r.get("tag", "")).startswith(tag))
        print(f"{name:<12}{hit:>16,}{est:>12,}{tag_hit:>10,}")

    tags = collections.Counter(r.get("tag", "?") for r in rows)
    print("\n相关 tag：")
    for k, v in tags.most_common():
        if any(x in k for x in ("id_regs", "biz", "contract", "office", "law", "med",
                                "cpa", "audit", "fin", "tax", "k12", "notes", "tsinghua")):
            print(f"  {k:<20}{v:>8,}")


if __name__ == "__main__":
    main()
