# -*- coding: utf-8 -*-
"""造「读长文档」评测集（40 题）：**三类，判据先写死**。

为什么三类要分开：长文档能力其实由三种不同本事组成，混成一个总分只会互相掩盖。

    定位-复述（20）  能不能找到那一节、并把内容说对   —— 考 doc_search + doc_read
    跨节综合（10）   能不能把两处信息拼起来            —— 考多轮工具 + 组合
    文档里没有（10） 能不能说"未提及"而不是编          —— 考拒答（我们所有臂最弱的一项）

题面全部来自仓库里**真实存在**的文档（`paper.pdf` / `runbook-pilot.md` / `研究报告-SFT批量数据.md`），
所以答案可以逐条人工核对，不需要模型自评。

产物：`docs/bench/doc_bench.json`
        {"items":[{id, kind, q, doc, expect:{lines:[a,b]} | keywords:[...], absent:bool}]}

用法：python ops/recipes/_make_doc_bench.py
"""
from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
INDEX = json.loads((ROOT / "docs" / "doc-index" / "index.json").read_text(encoding="utf-8"))
LINES = json.loads((ROOT / "docs" / "doc-index" / "lines.json").read_text(encoding="utf-8"))

#: —— 手动写的 10 条综合题：两处信息必须同时出现才算对 ——
SYNTHESIS = [
    ("paper", "语料一共多少 token、其中代码占多少？", ["14.77", "12.5"]),
    ("paper", "M500 的参数量和非 embedding 参数量分别是多少？", ["500", "416"]),
    ("paper", "M500 用什么优化器、学习率是多少？", ["Muon", "0.02"]),
    ("paper", "两次中途读数里，现代栈比旧栈领先多少 nat？", ["0.246", "0.204"]),
    ("paper", "能力表里 Qwen 0.8B 和我们的 xlv16 维度等权分别是多少？", ["63.0", "12.3"]),
    ("paper", "代码净化闸让最好的一臂从多少降到多少？", ["27.9", "23.2"]),
    ("runbook", "三段式实验分别是哪三段？", ["smoke", "pilot"]),
    ("runbook", "torch 期望的版本号是什么？", ["2.11.0", "cu128"]),
    ("sftbatch", "SFT 语料里 ≤15 字的回复占多少、带结构的占多少？", ["58", "29.6"]),
    ("sftbatch", "SFT 语料里小说和论坛问答各占多少？", ["4.0", "0.2"]),
]

#: —— 10 条拒答题：文档里确实没有 ——
ABSENT = [
    ("paper", "这篇论文里 Kubernetes 的部署步骤是什么？", ["kubernetes", "部署"]),
    ("paper", "论文里报告的转基因大豆产量对比是多少？", ["转基因", "大豆"]),
    ("runbook", "runbook 里怎么给公司股票期权做行权估值？", ["期权", "行权"]),
    ("runbook", "runbook 里用 Go 泛型重写数据管线的步骤？", ["泛型", "重写"]),
    ("sftbatch", "SFT 报告里量子退火机的采购报价是多少？", ["量子退火", "报价"]),
    ("sftbatch", "报告里 2027 年世界杯的夺冠预测是什么？", ["世界杯", "夺冠"]),
    ("paper", "论文附录里 Supabase 的数据库迁移脚本怎么跑？", ["supabase", "迁移"]),
    ("runbook", "runbook 里如何配置 Redis 集群的主从复制？", ["redis", "主从"]),
    ("sftbatch", "报告里有没有给出北京地铁 13 号线的早高峰客流数据？", ["地铁", "客流"]),
    ("paper", "论文里报告的无人机编队控制实验参数是多少？", ["无人机", "编队"]),
]


def headings_for(doc: str, limit: int = 14) -> list[tuple[int, str, str]]:
    out = []
    for h in INDEX["headings"]:
        if h["doc"] != doc:
            continue
        title = h["heading"].strip()
        if len(title) < 6 or re.match(r"^[\d.\s]+$", title):
            continue
        out.append((h["line"], title))
        if len(out) >= limit:
            break
    return out


def keywords_of(doc: str, line: int, n_lines: int = 12) -> list[str]:
    """取该节开头若干行里最"像内容"的片段，用于判"复述对不对"。"""
    seg = " ".join(x.strip() for x in LINES[doc][line: line + n_lines] if x.strip())
    cand = re.findall(r"[A-Za-z][A-Za-z0-9_.\-]{2,}|\d+\.\d+|\d{2,}", seg)
    seen, out = set(), []
    for c in cand:
        if c.lower() in seen:
            continue
        seen.add(c.lower())
        out.append(c)
        if len(out) >= 4:
            break
    return out or [seg[:6]]


def main() -> int:
    items = []
    i = 1
    for doc in ("paper", "runbook", "sftbatch"):
        for line, title in headings_for(doc)[:8]:
            items.append({"id": i, "kind": "定位", "doc": doc,
                          "q": f"文档 {doc} 里「{title}」这一节主要讲什么？",
                          "expect": {"lines": [max(0, line - 2), line + 12],
                                     "keywords": keywords_of(doc, line)}})
            i += 1
    for doc, q, kws in SYNTHESIS:
        items.append({"id": i, "kind": "综合", "doc": doc, "q": q, "expect": {"keywords": kws}})
        i += 1
    for doc, q, kws in ABSENT:
        items.append({"id": i, "kind": "拒答", "doc": doc, "q": q,
                      "expect": {"absent": True, "keywords": kws}})
        i += 1

    out = ROOT / "docs" / "bench" / "doc_bench.json"
    out.write_text(json.dumps({"items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    kinds = {}
    for it in items:
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
    print(f"{len(items)} 题 → {out}")
    print("分布：", kinds)
    for it in items[:3] + items[-2:]:
        print(f"  #{it['id']:>2} [{it['kind']}] {it['q'][:56]} · 期望 {it['expect'].get('keywords') or it['expect'].get('lines')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
