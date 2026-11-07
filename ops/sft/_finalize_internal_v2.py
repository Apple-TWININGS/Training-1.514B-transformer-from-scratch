# -*- coding: utf-8 -*-
"""internal_v2 最终定稿：严格去金额 + 工艺参数数值脱敏（两档产出）

用户已确立的两条规则在这里落地：
  1) **金额一律不进**（考核/罚款/津贴/招标门槛）—— 会变动 + 合理性未确认 + 无公开出处
  2) **核心工艺参数不外泄** —— 与金额同构，且更敏感（公司竞争力）

产出两档，供用户二选一（默认用 A）：
  A `sft_internal_v2_final_novalue.jsonl`  —— 数值全部脱敏（推荐）
  B `sft_internal_v2_final_raw.jsonl`      —— 保留数值（需用户明确接受风险）

脱敏做法：把「数字+单位」替换为「按工艺规程/技术文件规定的范围」，保留流程、原理、职责、
判据方向，使模型学到「怎么讲」而不是「背数值」。
"""
import json
import pathlib
import re

SRC = pathlib.Path("D:/_work/sft_out/sft_internal_v2.jsonl")
A_OUT = pathlib.Path("D:/_work/sft_out/sft_internal_v2_final_novalue.jsonl")
B_OUT = pathlib.Path("D:/_work/sft_out/sft_internal_v2_final_raw.jsonl")
REP = pathlib.Path("D:/_work/sft_out/report_final.md")

AMT_SENT = re.compile(
    r"[^。；\n]{0,80}?(?:考核|罚款|扣款|扣罚|处罚|惩处|津贴|奖励|补贴|奖金|"
    r"合同估算价|招标控制价|单项合同|人民币|\d[\d,，．.]*\s*(?:万元|元|块))[^。；\n]{0,80}?[。；\n]")
AMT_ANY = re.compile(r"\d[\d,，．.]*\s*(?:万元|元|块)|考核|罚款|津贴|奖励|补贴|招标控制价")

#: 工艺数值（温度/电压/尺寸/比例/品位/吨位/型号）
VAL = re.compile(
    r"(?:φ\s*\d+(?:\.\d+)?\s*[×xX*]\s*\d+(?:\.\d+)?\s*m|"
    r"\d+(?:\.\d+)?\s*[-–~至]\s*\d+(?:\.\d+)?\s*(?:℃|°C|%|％|V|A|kW|mm|吨|t)|"
    r"\d+(?:\.\d+)?\s*(?:℃|°C|%|％|V|mm|kW|吨/小时|t/h)|"
    r"\d{3,4}\s*[-–]\s*\d{3,4}\s*[-–]\s*\d{2,4}\s*V)")
PROC_CTX = re.compile(r"品位|熔炼|电压|温度|渣型|焙砂|焙烧|干燥|电炉|回转窑|渣|镍铁|配比|成分")


def strip_amounts(t: str) -> str:
    parts = re.split(r"(?<=[。；])", t)
    return "".join(p for p in parts if not AMT_SENT.search(p)).strip()


def desens(t: str) -> tuple[str, int]:
    n = len(VAL.findall(t))
    t2 = VAL.sub("按工艺规程规定的范围", t)
    return t2, n


rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
A, B = [], []
drop_amt = drop_short = 0
desens_items = desens_vals = 0
proc_items = 0

for r in rows:
    a = r["answer"]
    if AMT_ANY.search(a):
        a = strip_amounts(a)
        if len(a) < 250:
            drop_amt += 1
            continue
    if AMT_ANY.search(a):        #: 仍残留 -> 直接丢（不冒险）
        drop_amt += 1
        continue
    r = dict(r, answer=a)
    B.append(r)
    if PROC_CTX.search(a) and VAL.search(a):
        proc_items += 1
    a2, k = desens(a)
    if k:
        desens_items += 1
        desens_vals += k
    A.append(dict(r, answer=a2))

for p, data in ((A_OUT, A), (B_OUT, B)):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

out = ["# internal_v2 最终定稿\n",
       "| 项 | 值 |\n|---|---|",
       "| 原始生成 | %d 条 |" % len(rows),
       "| 金额清洗后丢弃 | %d 条 |" % drop_amt,
       "| **B 档（保留数值）** | **%d 条** |" % len(B),
       "| 其中含工艺参数 | %d 条 |" % proc_items,
       "| **A 档（数值脱敏，推荐）** | **%d 条** |" % len(A),
       "| 脱敏条目 / 替换数值 | %d 条 / %d 处 |" % (desens_items, desens_vals),
       "| A 档仍含金额 | %d 条 |" % sum(1 for r in A if AMT_ANY.search(r["answer"])),
       "",
       "- A 档：`%s`" % A_OUT,
       "- B 档：`%s`" % B_OUT,
       "\n## 脱敏前后对照\n"]
for rb, ra in zip(B[:2], A[:2]):
    if rb["answer"] != ra["answer"]:
        out.append("**Q**：%s" % rb["prompt"].replace("\n", " ").strip())
        out.append("\n*脱敏前*：%s" % rb["answer"][:260])
        out.append("\n*脱敏后*：%s\n" % ra["answer"][:260])

REP.write_text("\n".join(out), encoding="utf-8")
print("A=%d B=%d · 报告 %s" % (len(A), len(B), REP))
