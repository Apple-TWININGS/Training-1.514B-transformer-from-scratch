# -*- coding: utf-8 -*-
"""扫描 E:\\_oss_rules_txt，找出含生产参数的文档并分类统计。"""
import pathlib
import re
from collections import Counter

SRC = pathlib.Path(r"E:\_oss_rules_txt")
OUT = pathlib.Path("D:/_work/param_scan.md")

UNITS = {
    "温度": re.compile(r"\d+\s*(?:℃|°C|摄氏度)"),
    "比例/百分": re.compile(r"\d+(?:\.\d+)?\s*[%％]"),
    "压力": re.compile(r"\d+(?:\.\d+)?\s*(?:MPa|kPa|Pa|公斤压力|mpa)"),
    "流量": re.compile(r"\d+(?:\.\d+)?\s*(?:m3/h|m³/h|t/h|吨/小时|L/min)"),
    "电参数": re.compile(r"\d+(?:\.\d+)?\s*(?:V|kV|A|kA|kW|kWh|度电)"),
    "尺寸": re.compile(r"[φΦ]\s*\d+(?:\.\d+)?(?:\s*[×xX*]\s*\d+(?:\.\d+)?)?"),
    "重量": re.compile(r"\d+(?:\.\d+)?\s*(?:吨|t|公斤|kg)"),
    "品位/成分": re.compile(r"(?:Ni|Fe|Cr|C|Si|MgO|SiO2|S|P)\s*(?:品位|含量)?\s*[为在：:]?\s*\d+(?:\.\d+)?\s*[%％]?"),
    "转速": re.compile(r"\d+(?:\.\d+)?\s*(?:r/min|rpm|转/分)"),
    "时间/周期": re.compile(r"\d+(?:\.\d+)?\s*(?:小时|h|分钟|min|天|班)"),
}

rows = []
for f in sorted(SRC.glob("*.txt")):
    t = f.read_text(encoding="utf-8", errors="ignore")
    hits = {k: len(p.findall(t)) for k, p in UNITS.items()}
    tot = sum(hits.values())
    if tot >= 3:
        rows.append((tot, f.stem, len(t), hits))

rows.sort(reverse=True)
out = ["# 制度/培训文本里的生产参数扫描\n",
       "共扫描 %d 个 txt；含 ≥3 处参数的 %d 个。\n" % (len(list(SRC.glob('*.txt'))), len(rows)),
       "| 文档 | 字数 | 参数处数 | 主要类型 |\n|---|---:|---:|---|"]
for tot, name, n, hits in rows[:25]:
    top = ", ".join("%s×%d" % (k, v) for k, v in
                    sorted(hits.items(), key=lambda kv: -kv[1])[:3] if v)
    out.append("| %s | %d | %d | %s |" % (name[:44], n, tot, top))

agg = Counter()
for tot, name, n, hits in rows:
    for k, v in hits.items():
        agg[k] += v
out.append("\n## 全局类型统计\n")
out.append("| 类型 | 命中总数 |\n|---|---:|")
for k, v in agg.most_common():
    out.append("| %s | %d |" % (k, v))

OUT.write_text("\n".join(out), encoding="utf-8")
print("含参数的文档 %d 个 · 报告 %s" % (len(rows), OUT))
