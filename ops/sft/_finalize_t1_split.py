# -*- coding: utf-8 -*-
"""T1 细分：只对真工艺脱敏，编码规则与集团文化/历史恢复原文。

依据（2026-11-08 抽样 6 条对照后确认）：
  · 真工艺（RKEF/冶炼/设备/安全作业）→ 脱敏有价值：流程与原理保留、数值变定性
  · **编码规则**（采购单号、部门缩写）→ 脱敏后变空话（「按规则取固定字符数」），
    原始编码本身不涉密、也不涉金额 → 恢复原文
  · **集团文化/企业史**（1992 年保税区等）→ 公开信息，与工艺无关 → 恢复原文
"""
import json
import pathlib
import re
from collections import Counter

RAW = pathlib.Path("D:/_work/sft_out/sft_internal_v2_final_raw.jsonl")
PREV = pathlib.Path("D:/_work/sft_out/sft_internal_v2_final.jsonl")
OUT = pathlib.Path("D:/_work/sft_out/sft_internal_v3_final.jsonl")
REP = pathlib.Path("D:/_work/sft_out/report_v3.md")

KEEP_DESENS = re.compile(r"RKEF|冶炼|电炉|回转窑|焙烧|水淬|干燥窑|危化|能源介质|煤粉|"
                         r"设备分级|作业安全|车辆维修|产品质量|涂装|应急|特种设备")
RESTORE = re.compile(r"编码|编号|缩写|代码规则|VI|企业文化|集团|风控|廉洁|社招|校招|"
                     r"公文|人力资源|人力资源体系|保税区|初创")

raw = {r["prompt"]: r for r in
       (json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines() if l.strip())}
prev = {r["prompt"]: r for r in
        (json.loads(l) for l in PREV.read_text(encoding="utf-8").splitlines() if l.strip())}

final, tier = [], Counter()
for k, p in prev.items():
    r0 = raw.get(k, p)
    t = p.get("tier", "T3")
    if t == "T1_工艺_脱敏":
        s = r0.get("src_file", "") + " " + k
        if KEEP_DESENS.search(s) and not RESTORE.search(s):
            r2 = dict(p, tier="T1a_工艺_脱敏")
        else:
            r2 = dict(r0, tier="T1b_非工艺_恢复")
    else:
        r2 = dict(p)
    tier[r2["tier"]] += 1
    final.append(r2)

with OUT.open("w", encoding="utf-8") as f:
    for r in final:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

AMT = re.compile(r"\d[\d,，．.]*\s*(?:万元|元|块)|考核|罚款|津贴|奖励|补贴|招标控制价")
out = ["# internal_v3 最终（T1 细分后）\n", "| 档 | 条数 |\n|---|---:|"]
for k, v in tier.most_common():
    out.append("| %s | %d |" % (k, v))
out += ["", "| 校验 | 值 |\n|---|---|",
        "| 总条数 | %d |" % len(final),
        "| 仍含金额 | %d |" % sum(1 for r in final if AMT.search(r["answer"])),
        "| 输出 | `%s` |" % OUT, ""]
REP.write_text("\n".join(out), encoding="utf-8")
print(dict(tier), "总", len(final), "· 报告", REP)
