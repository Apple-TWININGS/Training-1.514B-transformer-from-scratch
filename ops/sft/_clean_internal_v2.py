# -*- coding: utf-8 -*-
"""清洗 internal_v2 的金额残留，产出最终文件。

规则（已确立）：含金额/罚款/津贴/招标门槛的**整句**删除；删完若过短则整条丢弃。
另外把「工艺参数」单独统计出来 —— 那是公司核心资产，是否进 SFT 需要用户确认。
"""
import json
import pathlib
import re

SRC = pathlib.Path("D:/_work/sft_out/sft_internal_v2.jsonl")
OUT = pathlib.Path("D:/_work/sft_out/sft_internal_v2_clean.jsonl")
REP = pathlib.Path("D:/_work/sft_out/report_clean.md")

AMT_SENT = re.compile(
    r"[^。；\n]{0,80}?(?:考核|罚款|扣款|扣罚|处罚|惩处|津贴|奖励|补贴|奖金|"
    r"合同估算价|招标控制价|单项合同|人民币|\d[\d,，．.]*\s*(?:万元|元|块))[^。；\n]{0,80}?[。；\n]")
AMT_ANY = re.compile(r"\d[\d,，．.]*\s*(?:万元|元|块)|考核|罚款|津贴|奖励|补贴|招标控制价")
#: 工艺参数：温度/尺寸/比例/品位
PROC = re.compile(r"\d+\s*(?:℃|°C|毫米|mm|米|m|吨|t|%|％)|φ\d|Ni\s*品位|Fe/Ni|SiO2/MgO|"
                  r"[一二三四五六七八九十]+\s*[-–~至]\s*\d+\s*(?:℃|%|％)")

rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
kept, dropped, cleaned = [], 0, 0
for r in rows:
    a = r["answer"]
    if not AMT_ANY.search(a):
        kept.append(r)
        continue
    parts = re.split(r"(?<=[。；])", a)
    rest = "".join(p for p in parts if not AMT_SENT.search(p)).strip()
    if len(rest) < 250:
        dropped += 1
        continue
    cleaned += 1
    r = dict(r, answer=rest)
    kept.append(r)

proc = [r for r in kept if PROC.search(r["answer"])]
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

out = ["# internal_v2 最终清洗\n",
       "| 项 | 值 |\n|---|---|",
       "| 原始 | %d 条 |" % len(rows),
       "| 含金额需处理 | %d 条 |" % (cleaned + dropped),
       "| 剔除整句后保留 | %d 条 |" % cleaned,
       "| 过短丢弃 | %d 条 |" % dropped,
       "| **最终保留** | **%d 条** |" % len(kept),
       "| 仍含金额残留 | **%d 条** |" % sum(1 for r in kept if AMT_ANY.search(r["answer"])),
       "| 含工艺参数（温度/尺寸/品位） | %d 条 |" % len(proc),
       "\n输出：`%s`\n" % OUT]
if proc:
    out.append("## 含工艺参数的样例（是否进 SFT 请确认）\n")
    for r in proc[:3]:
        out.append("**Q**：%s" % r["prompt"].replace("\n", " ").strip())
        out.append("**A**：%s\n" % r["answer"][:300])
REP.write_text("\n".join(out), encoding="utf-8")
print("最终 %d 条 · 报告 %s" % (len(kept), REP))
