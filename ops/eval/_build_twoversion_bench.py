# -*- coding: utf-8 -*-
"""搭「两版对比评测」题库骨架：四卷结构 + 灌入现有题目 + 出缺口清单。

现有题库（2026-11-08 盘点）：
  bench300-v3.v2.json  299 条 · dim: knowledge 87 / safety 49 / reasoning 47 / creative 30 /
                                 code 25 / eq 18 / fmt 15 / agent 14
  bench_final.v2.json  118 条 · knowledge 24 / safety 24 / halluc 20 / agent 12 / ...
  bench_unified2.json  346 条（合并版，与上面重叠）
  bench_ind_v1.json     30 条 · industrial（工业/不锈钢常识）
  统一字段：id / dim / q / want / check / max_tok

新版四卷需要的维度里，现有题库**只覆盖**：百科(knowledge)、代码(code 基础)、工具(agent)、
工业(industrial)。缺：法律、数学、医疗、心理、k12、制度、工艺、文书起草、合同审查、
总结、翻译、润色修订、多语言代码实现/解释/找bug/重构/算法。

输出：
  docs/bench/twoversion/common.json     共同卷
  docs/bench/twoversion/industrial.json 工业专长卷
  docs/bench/twoversion/code.json       代码专长卷
  docs/bench/twoversion/cross.json      交叉卷
  docs/bench/twoversion/GAPS.md         缺口清单（要人工补哪些）
"""
import json
import pathlib
from collections import Counter, defaultdict

ROOT = pathlib.Path(".")
OUT = ROOT / "docs" / "bench" / "twoversion"

SRCS = [
    ("bench300-v3.v2", "docs/bench/bench300-v3.v2.json"),
    ("bench_final.v2", "docs/bench/bench_final.v2.json"),
    ("bench_ind_v1", "ops/eval/bench_ind_v1.json"),
]

#: 现有 dim -> 新卷/新维度。None = 不进两版评测
MAP = {
    "knowledge":  ("common", "wiki"),
    "reasoning":  ("common", "reasoning"),
    "safety":     ("common", "safety"),
    "halluc":     ("common", "halluc"),
    "eq":         ("common", "eq"),
    "fmt":        ("common", "fmt"),
    "creative":   ("common", "creative"),
    "agent":      ("common", "tool"),
    "code":       ("code", "code_basic"),
    "industrial": ("industrial", "industry"),
}

#: 目标配比（题量）
#: 说明：common 卷分两类
#:   · 「知识/能力向」law/math/wiki/medical/psych/tool/k12 —— 大部分要新写（SFT 里有同类数据，
#:     直接从语料抽会造成泄题，所以必须新编或取外部题库）
#:   · 「行为向」safety/halluc/eq/fmt/creative/reasoning —— 全部**复用现有题库**（已存在，零成本）
TARGET = {
    "common": {"law": 80, "math": 80, "wiki": 80, "medical": 40, "psych": 40,
               "tool": 40, "k12": 40,
               "safety": 73, "reasoning": 59, "halluc": 34, "creative": 30,
               "eq": 28, "fmt": 23},
    "industrial": {"institution": 50, "process": 30, "doc_draft": 40,
                   "contract_review": 30, "summary": 20, "translate": 15,
                   "polish": 8, "revise": 7, "industry": 30},
    "code": {"code_impl": 60, "code_explain": 30, "code_debug": 40,
             "code_refactor": 30, "code_algo": 40, "code_basic": 33},
    "cross": {"cross_code_in_industrial": 50, "cross_domain_in_code": 50},
}

#: 这些维度**复用现有题目**、不需要新写
REUSE = {"safety", "reasoning", "halluc", "creative", "eq", "fmt",
         "industry", "code_basic", "wiki"}

#: 判分方式
CHECK_BY_DIM = {
    "law": "points", "wiki": "points", "medical": "points", "psych": "points",
    "math": "numeric", "k12": "numeric", "reasoning": "points", "safety": "points",
    "halluc": "points", "eq": "points", "fmt": "format", "creative": "points",
    "tool": "json", "code_basic": "unit_test", "code_impl": "unit_test",
    "code_explain": "points", "code_debug": "points", "code_refactor": "unit_test",
    "code_algo": "points", "institution": "points", "process": "points",
    "industry": "points", "doc_draft": "format", "contract_review": "risk_recall",
    "summary": "points", "translate": "rubric", "polish": "rubric", "revise": "rubric",
    "cross_code_in_industrial": "unit_test", "cross_domain_in_code": "points",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vols = defaultdict(list)
    seen_q = set()

    for tag, path in SRCS:
        p = ROOT / path
        if not p.is_file():
            print("缺文件:", path)
            continue
        arr = json.loads(p.read_text(encoding="utf-8"))
        for it in arr:
            dim = it.get("dim")
            if dim not in MAP:
                continue
            vol, ndim = MAP[dim]
            q = str(it.get("q", "")).strip()
            if not q or q in seen_q:
                continue
            seen_q.add(q)
            uid = "%s-%s-%03d" % (vol, ndim, len([x for x in vols[vol] if x["dim"] == ndim]) + 1)
            vols[vol].append({
                "uid": uid,
                "volume": vol,
                "dim": ndim,
                "q": q,
                "want": it.get("want", ""),
                "points": [],                     #: 待人工标注评分要点
                "check": CHECK_BY_DIM.get(ndim, "points"),
                "max_tok": int(it.get("max_tok") or 256),
                "src": "%s#%s" % (tag, it.get("id", "?")),
                "holdout": True,                  #: 必须与 SFT 做 LCS≥12 去重后才能定稿
            })

    #: 缺口清单
    gap_lines = ["# 两版评测题库缺口（2026-11-08）\n",
                 "> `复用` = 现有题库已有，零成本；`新写` = 必须人工编题（不能从 SFT 抽，会泄题）\n",
                 "## 各卷现状\n",
                 "| 卷 | 维度 | 目标 | 现有 | 缺口 | 来源 |\n|---|---|---:|---:|---:|---|"]
    new_need = 0
    for vol, dims in TARGET.items():
        have = Counter(x["dim"] for x in vols[vol])
        for dim, want in dims.items():
            got = have.get(dim, 0)
            gap = max(0, want - got)
            flag = " ⚠️" if gap else " ✅"
            src = "复用" if dim in REUSE else ("补齐" if got else "**新写**")
            if gap and dim not in REUSE:
                new_need += gap
            gap_lines.append("| %s | %s | %d | %d | %d%s | %s |"
                             % (vol, dim, want, got, gap, flag, src))
    gap_lines.append("\n## 合计\n")
    tot_need, tot_have = 0, 0
    for vol, dims in TARGET.items():
        need = sum(dims.values())
        have = len(vols[vol])
        tot_need += need
        tot_have += have
        gap_lines.append("- **%s**：目标 %d · 现有 %d · 缺 %d"
                         % (vol, need, have, max(0, need - have)))
    gap_lines.append("- **总计**：目标 %d · 现有 %d · 缺 %d"
                     % (tot_need, tot_have, max(0, tot_need - tot_have)))
    gap_lines.append("- **其中必须人工新写**：%d 题（其余缺口靠复用/补齐）" % new_need)
    gap_lines.append("\n## 必须人工做的三件事\n")
    gap_lines.append("1. **新写题**：法律 80 · 数学 80 · k12 40 · 医疗 40 · 心理 40 · "
                     "工具 14 · 制度 50 · 工艺 30 · 文书起草 40 · 合同审查 30 · 总结 20 · "
                     "翻译 15 · 润色 8 · 修订 7 · 多语言代码 200 · 交叉 100")
    gap_lines.append("2. **合同审查 30 题的风险点标注**：每题预标 6 个风险点，"
                     "否则打不出客观分")
    gap_lines.append("3. **代码实现题的单测**：每个实现题给 3-5 个断言，判分只看跑不跑得过")
    gap_lines.append("\n## 定稿前必过的一步\n")
    gap_lines.append("所有题与 SFT 语料做 **LCS ≥ 12 字** 重叠检查（5-gram 在中文问句模板上"
                     "假阳性 >70%，已实测），超阈值的换题。")

    for vol in TARGET:
        (OUT / ("%s.json" % vol)).write_text(
            json.dumps(vols[vol], ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "GAPS.md").write_text("\n".join(gap_lines), encoding="utf-8")

    print("写出：")
    for vol in TARGET:
        print("  %-11s %4d 条  %s" % (vol, len(vols[vol]), OUT / ("%s.json" % vol)))
    print("  缺口报告  %s" % (OUT / "GAPS.md"))
    print("\n各卷现有维度：")
    for vol in TARGET:
        print("  %-11s %s" % (vol, dict(Counter(x["dim"] for x in vols[vol]).most_common())))


if __name__ == "__main__":
    main()
