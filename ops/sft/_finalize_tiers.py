# -*- coding: utf-8 -*-
"""按「敏感性三档」收尾：只有公司工艺参数才脱敏，国标值恢复原样。

为什么要分档（用户 2026-11-08 追问「制度里应该有生产参数」）：
  · 全删数字是过度脱敏 —— 把国标/行标值也删了（例：《防雷接地管理规定》的
    接地电阻、爆炸危险区域 20/21/22 区、6m 范围，来自 GB 50057/GB 3836，公开）；
  · 这些标准值对工业助手恰恰很有用，删掉反而是损失。

三档：
  T1 公司工艺参数（RKEF、危化品储存、产线特定数值）→ **脱敏**
  T2 国家/行业标准值（防雷/接地/消防/爆炸危险/电气）→ **保留原文**
  T3 管理阈值（时限/比例/重量门槛）→ 保留原文（与金额绑定的句子已在上一轮剥掉）
"""
import json
import pathlib
import re
from collections import Counter

RAW = pathlib.Path("D:/_work/sft_out/sft_internal_v2_final_raw.jsonl")
DES = pathlib.Path("D:/_work/sft_out/sft_internal_v2_final_novalue.jsonl")
OUT = pathlib.Path("D:/_work/sft_out/sft_internal_v2_final.jsonl")
REP = pathlib.Path("D:/_work/sft_out/report_final2.md")

T2_FILES = re.compile(r"防雷|接地|消防|爆炸|电气|供电|配电|照明|绝缘")
T1_FILES = re.compile(r"RKEF|工艺|危险化学品|能源介质|煤粉|焙烧|电炉|回转窑")

raw = {r["prompt"]: r for r in
       (json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines() if l.strip())}
des = {r["prompt"]: r for r in
       (json.loads(l) for l in DES.read_text(encoding="utf-8").splitlines() if l.strip())}

final, tagc = [], Counter()
for k, r in raw.items():
    src = r.get("src_file", "")
    d = des.get(k, r)
    if r["answer"] != d["answer"] and T2_FILES.search(src):
        r2 = dict(r, tier="T2_标准值_保留")
    elif r["answer"] != d["answer"]:
        r2 = dict(d, tier="T1_工艺_脱敏")
    else:
        r2 = dict(r, tier="T3_无变更")
    tagc[r2["tier"]] += 1
    final.append(r2)

with OUT.open("w", encoding="utf-8") as f:
    for r in final:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

AMT = re.compile(r"\d[\d,，．.]*\s*(?:万元|元|块)|考核|罚款|津贴|奖励|补贴|招标控制价")
out = ["# internal_v2 最终版（敏感性三档）\n",
       "| 档 | 条数 | 含义 |\n|---|---:|---|"]
for k in ("T1_工艺_脱敏", "T2_标准值_保留", "T3_无变更"):
    out.append("| %s | %d | |" % (k.replace("_", " "), tagc[k]))
out += ["", "| 校验 | 值 |\n|---|---|",
        "| 总条数 | %d |" % len(final),
        "| 仍含金额 | %d |" % sum(1 for r in final if AMT.search(r["answer"])),
        "| 输出 | `%s` |" % OUT, ""]

#: 恢复的 T2 样例（证明国标值回来了）
out.append("## T2 恢复样例（国标值不再被删）\n")
n = 0
for r in final:
    if r["tier"] == "T2_标准值_保留":
        n += 1
        if n > 2:
            break
        out.append("**Q**：%s" % r["prompt"].replace("\n", " ").strip())
        out.append("**A**：%s\n" % r["answer"][:280])

REP.write_text("\n".join(out), encoding="utf-8")
print("最终 %d 条 · %s · 报告 %s" % (len(final), dict(tagc), REP))
