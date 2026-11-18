# -*- coding: utf-8 -*-
"""合并三份演示数据 → 最终训练集（2026-11-18）

优先级（高 → 低）：
  1. `_gen_demo_extra`：OSS 官网口径 + RKEF 培训课件 + 风控文化（人工写，最准）
  2. `_gen_demo_knowledge`：象屿集团文化 + 通用行业常识
  3. `_build_demo_from_docs` 产出的制度条款问答（自动抽，兜底）

去重规则：按**问句**去重；同一问句只保留优先级最高的一条。

用法：
  python ops/sft/_build_demo_final.py --docs D:\\from-laptop\\demo_docs.jsonl \
      --out D:\\from-laptop\\demo_final.jsonl --max-q 210 --repeat 3
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ops" / "sft"))

import _gen_demo_extra  # noqa: E402
import _gen_demo_knowledge  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-q", type=int, default=210)
    ap.add_argument("--n-extra", type=int, default=101)
    ap.add_argument("--n-know", type=int, default=45)
    ap.add_argument("--n-docs", type=int, default=70)
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()

    picked: list[tuple[str, str, str]] = []
    seen = set()

    def take(pairs, source: str, quota: int) -> int:
        n = 0
        for q, ans in pairs:
            if n >= quota:
                break
            if q in seen:
                continue
            seen.add(q)
            picked.append((q, ans, source))
            n += 1
        return n

    CULT = ("五大理念", "宪章", "使命", "愿景", "五星行为", "企业精神", "核心价值观",
            "风险第一", "制度治企", "三大主线", "草根精神", "长期主义", "合作共赢",
            "廉洁", "合规", "采购", "招标", "工程", "供应商")
    know = list(_gen_demo_knowledge.ITEMS)
    know.sort(key=lambda qa: -sum(1 for k in CULT if k in qa[0]))
    take(_gen_demo_extra.ITEMS, "extra", a.n_extra)
    take(know, "knowledge", a.n_know)

    doc_rows = [json.loads(l) for l in open(a.docs, encoding="utf-8") if l.strip()]
    PRIO = ("招标", "投标", "评标", "采购", "供应商", "比价", "询价", "合同", "结算", "验收", "内审", "审计", "三重一大")
    doc_pairs, dseen = [], set()
    for r in doc_rows:
        q = r["prompt"].replace("问：", "").rstrip("答：").strip()
        if q in dseen:
            continue
        dseen.add(q)
        ans = r["answer"].strip()
        if len(ans) > 200:
            cut = max(ans.rfind("。", 0, 200), ans.rfind("；", 0, 200))
            ans = ans[: cut + 1] if cut > 80 else ans[:200]
        prio = sum(1 for k in PRIO if k in q or k in ans)
        doc_pairs.append((prio, q, ans))
    doc_pairs.sort(key=lambda x: -x[0])
    take([(q, a) for _, q, a in doc_pairs], "docs", a.n_docs)

    rows = []
    for q, ans, src in picked:
        for _ in range(a.repeat):
            rows.append({"tag": f"demo_{src}", "prompt": f"问：{q}\n答：", "answer": ans})

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    src = collections.Counter(s for _, _, s in picked)
    print(f"唯一题 {len(picked)} 条（extra {src['extra']} · knowledge {src['knowledge']} · docs {src['docs']}）")
    print(f"× {a.repeat} 遍 = {len(rows)} 行 → {out}")
    lens = [len(ans) for _, ans, _ in picked]
    print(f"答案长度：最短 {min(lens)} · 平均 {round(sum(lens)/len(lens),1)} · 最长 {max(lens)}")
    print("\n抽样 5 条：")
    for q, ans, s in picked[:5]:
        print(f"  [{s}] {q}\n      {ans[:80]}")


if __name__ == "__main__":
    main()
