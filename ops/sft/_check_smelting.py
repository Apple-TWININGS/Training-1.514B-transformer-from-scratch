# -*- coding: utf-8 -*-
"""查 SFT 里有没有冶炼/镍铁知识（2026-11-13）"""
import collections
import io
import json

FILES = {
    "A_pro": "/root/autodl-tmp/sft/sft_pro_A.json",
    "B_pro": "/root/autodl-tmp/sft/sft_pro_v5.json",
    "B_gen": "/root/autodl-tmp/sft/sft_general_v5.json",
}
KW = {
    "镍/镍铁": r"(镍|镍铁|红土镍矿|镍矿|NPI|ferronickel)",
    "冶炼工艺": r"(冶炼|熔炼|焙烧|烧结|高炉|转炉|电炉|RKEF|HPAL|湿法|火法|浸出|电解)",
    "不锈钢": r"(不锈钢|304|316L|铬铁|铬镍)",
    "钢铁": r"(钢铁|炼钢|连铸|热轧|冷轧|球团|焦化)",
    "工艺参数": r"(品位|回收率|炉温|渣型|碱度|还原剂|电极|炉衬)",
    "矿业安全": r"(尾矿|矿渣|粉尘|高温作业|煤气|受限空间)",
}

for name, path in FILES.items():
    try:
        rows = json.load(io.open(path, encoding="utf-8"))["sft"]
    except Exception as e:
        print(f"{name}: 读取失败 {e}")
        continue
    import re
    text = []
    for r in rows:
        text.append(str(r.get("prompt", "")) + " " + str(r.get("answer", ""))[:300])
    blob = "\n".join(text)
    print(f"\n{name}: {len(rows):,} 条")
    for k, pat in KW.items():
        n = len(re.findall(pat, blob, re.I))
        print(f"  {k:<10}{n:>8,}")
    #: 抽样看是否真有成段的镍铁内容
    n_hit = 0
    for r in rows:
        s = str(r.get("prompt", "")) + str(r.get("answer", ""))
        if re.search(r"(镍铁|红土镍矿|RKEF)", s, re.I):
            if n_hit < 2:
                print(f"    样例[{r.get('tag')}] {str(r.get('prompt'))[:52]}")
                print(f"         → {str(r.get('answer'))[:70]}")
            n_hit += 1
    print(f"  含「镍铁/红土镍矿/RKEF」的记录：{n_hit:,} 条")
