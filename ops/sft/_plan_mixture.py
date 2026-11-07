# -*- coding: utf-8 -*-
"""SFT 配比方案计算器：给定目标占比与总量，算出每类的采样/丢弃倍数。

约束：
  · 过采样倍数上限 MAX_REP（默认 4×）——超过就背样本
  · 若某类可用量不足以支撑目标占比，自动降到 MAX_REP 允许的上限，并报告"缺口"
输出：每类 可用 / 目标条数 / 倍数 / 实际占比 / 缺口
"""
import json
import pathlib
from collections import Counter

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean2.json")
MAX_REP = 4.0
TOTAL = 200_000          #: 目标 SFT 条数（原 583k 太大，且 law/math 占比过高）

#: 目标占比（按 tag 归组）
GROUPS = {
    "law_qa":          {"tags": ["law_qa", "lawfirm", "lawfirm_legacy"], "want": 0.08},
    "cot_math":        {"tags": ["cot_math", "math_numina"], "want": 0.08},
    "制度与工艺":        {"tags": ["internal", "internal_v2"], "want": 0.05},
    "法典原文":          {"tags": ["id_regs"], "want": 0.04},
    "百科知识":          {"tags": ["kb_baike", "baike_生物", "baike_计算机", "baike_政治",
                                "baike_地理", "baike_教育", "baike_生活", "baike_美术",
                                "baike_语文", "baike_数学", "baike_历史", "baike_化学"], "want": 0.14},
    "代码":            {"tags": ["code_impl", "code_zh", "code"], "want": 0.10},
    "长文/书籍":        {"tags": ["longform_book", "longform", "longform_v2"], "want": 0.10},
    "k12":             {"tags": ["k12"], "want": 0.05},
    "医疗":            {"tags": ["medical"], "want": 0.05},
    "工具调用":          {"tags": ["tool_seed", "tool_lookup_ce"], "want": 0.05},
    "安全拒答":          {"tags": ["refusal_A", "refusal_B", "refusal_C", "refusal_D",
                                "refusal_E", "refusal_F"], "want": 0.04},
    "采购与招投标":       {"tags": ["tender", "tender_legacy"], "want": 0.03},
    "审计与财务":        {"tags": ["cpa", "judgement_zh", "annual_report"], "want": 0.03},
    "常识与生活":        {"tags": ["life_kb", "life_kb_gen", "dialog", "life"], "want": 0.04},
}

d = json.loads(P.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d
cnt = Counter(x.get("tag", "?") for x in it)
total_have = len(it)

used, covered = set(), 0
rows = []
for name, g in GROUPS.items():
    have = sum(cnt.get(t, 0) for t in g["tags"])
    used |= set(g["tags"])
    covered += have
    want_n = int(g["want"] * TOTAL)
    if have == 0:
        rows.append((name, 0, want_n, 0.0, 0.0, want_n))
        continue
    rep = want_n / have
    if rep > MAX_REP:
        actual = int(have * MAX_REP)
        rows.append((name, have, actual, MAX_REP, actual / TOTAL, want_n - actual))
    else:
        rows.append((name, have, want_n, rep, want_n / TOTAL, 0))

rest = total_have - covered
rest_tags = [t for t in cnt if t not in used]
rest_n = sum(cnt[t] for t in rest_tags)
rows.append(("其他（未归类）", rest_n, min(rest_n, TOTAL - sum(r[2] for r in rows)),
             0, 0, 0))

print("底集 %d 条 · 目标总量 %d 条 · 过采样上限 %.1f×\n" % (total_have, TOTAL, MAX_REP))
print("  %-14s %9s %9s %7s %8s %9s" %
      ("分组", "可用", "目标条数", "倍数", "实际占比", "缺口"))
tot_target = 0
short = []
for name, have, target, rep, share, gap in rows:
    tot_target += target
    if gap > 0:
        short.append((name, gap))
    print("  %-14s %9d %9d %6.2f× %7.2f%% %9s"
          % (name, have, target, rep, 100 * share, ("-%d" % gap) if gap else ""))

print("\n目标合计 %d 条" % tot_target)
if short:
    print("\n=== 数据量不足、需补数据的分组 ===")
    for name, gap in short:
        need = int(gap / MAX_REP)
        print("  %-14s 缺口 %6d 条 → 至少再生成 %5d 条原始数据（按 %.1f× 过采样）"
              % (name, gap, need, MAX_REP))
print("\n未归类 tag（可考虑并入上表或丢弃）：")
for t in sorted(rest_tags, key=lambda x: -cnt[x])[:12]:
    print("  %-20s %6d" % (t, cnt[t]))
