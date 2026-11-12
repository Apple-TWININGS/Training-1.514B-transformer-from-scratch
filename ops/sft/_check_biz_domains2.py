# -*- coding: utf-8 -*-
"""盘点「业务域真知识」在 SFT 里有多少（2026-11-13）

与上一版的区别：**排除假阳性**——
  · tag 属于 honesty/refusal/tool/format/eq 的（那些是"假装知道"或工具参数）
  · 答案 < 80 字的（短答不构成知识）
  · 关键词只出现在 prompt 里的（题目提到 ≠ 答案会讲）
"""
from __future__ import annotations

import collections
import io
import json
import re

PATH = "/root/autodl-tmp/sft/sft_pro_v5.json"
EXCLUDE_TAGS = ("honesty", "refusal", "tool_", "loop_", "format", "eq", "shape_anchor")

DOMAINS = {
    "镍铁/冶炼": r"(镍铁|红土镍矿|RKEF|HPAL|NPI|ferronickel|镍矿)",
    "冶炼工艺": r"(冶炼|熔炼|焙烧|烧结|高炉|转炉|电炉|湿法冶金|浸出)",
    "关务/贸易合规": r"(报关|清关|关税|原产地证|进出口|保税|加工贸易|AEO|HS\s?编码|关务)",
    "海关法规": r"(海关法|海关总署|海关监管|缉私|通关单|检验检疫)",
    "工程建设": r"(工程建设|施工总承包|监理|造价|竣工验收|工程变更|签证|索赔)",
    "设备管理": r"(设备台账|点检|维保|TPM|备件|设备完好率|检修计划|润滑)",
    "物流仓储": r"(仓储|运输|货代|船期|堆场|装卸|库存周转|配送|物流成本)",
    "招投标": r"(招投标|投标|招标|评标|中标)",
    "GB/行业标准": r"(GB/?T?\s?\d{3,}|行业标准|国家标准)",
    "审计合规": r"(审计|内审|内控|合规)",
    "金融财务": r"(财务报表|资产负债|现金流量|融资|授信)",
    "税务": r"(增值税|所得税|发票|纳税|抵扣)",
    "印尼法规": r"(印尼|Indonesia|PMK|PPh|PPN)",
    "CPA": r"(CPA|注册会计师|审计准则)",
}


def main():
    rows = json.load(io.open(PATH, encoding="utf-8"))["sft"]
    print(f"{PATH.split('/')[-1]}: {len(rows):,} 条\n")
    print(f"{'领域':<16}{'真知识条数':>10}{'全命中':>9}{'误命中':>8}")
    samples = collections.defaultdict(list)
    for name, pat in DOMAINS.items():
        rx = re.compile(pat, re.I)
        real = allhit = 0
        for r in rows:
            tag = str(r.get("tag", ""))
            q = str(r.get("prompt", ""))
            a = str(r.get("answer", ""))
            if not rx.search(q) and not rx.search(a):
                continue
            allhit += 1
            if (any(tag.startswith(t) for t in EXCLUDE_TAGS)
                    or len(a) < 80 or not rx.search(a)):
                continue
            real += 1
            if len(samples[name]) < 2:
                samples[name].append((tag, q[:46], a[:60]))
        print(f"{name:<16}{real:>10,}{allhit:>9,}{allhit-real:>8,}")

    print("\n=== 真知识样例 ===")
    for name, ss in samples.items():
        print(f"\n[{name}]")
        for tag, q, a in ss:
            print(f"  ({tag}) {q}")
            print(f"      → {a}")


if __name__ == "__main__":
    main()
