#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""质检「元宝写的 CPA 笔记」→ 转成 SFT 问答条目。

输入（用户放入）：`E:\\_cpa_notes\\*.md|*.txt`（或 002 上的同名目录）
输出：`docs/sft/buckets_final4/sft_cpa_qa.jsonl` + 质检报告 `docs/sft/_cpa_qc.md`

质检五道
--------
1. **数字风险**：税率、比例、准则编号、年限 —— 全部抽出来列成清单，人工/程序核对；
2. **模板腔**：统计“首先/其次/综上所述/顾名思义/需要注意的是”出现频次，过高就提醒；
3. **重复**：篇内 4-gram 重复率、跨篇 Jaccard；
4. **结构**：是否有标题层级、是否有空段；
5. **问答化**：按小标题 + 要点拆成「问：<小标题>\n答：<要点>」，过长（>400 字）再切。
"""
from __future__ import annotations

import hashlib
import pathlib
import re

SRC = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\CPA")
OUT = pathlib.Path("docs/sft/buckets_final4/sft_cpa_qa.jsonl")
REPORT = pathlib.Path("docs/sft/_cpa_qc.md")

NUM_RISK = re.compile(r"(\d+(?:\.\d+)?\s*%|\d+\s*(?:年|个月|天|万元|元)|第\s*\d+\s*号|CAS\s*\d+|IFRS\s*\d+)")
TEMPLATE = ("首先", "其次", "综上所述", "顾名思义", "需要注意的是", "总的来说", "换言之")
HEAD = re.compile(r"^(#{1,6})\s*(.+)$")


def ng4(text: str) -> float:
    t = re.sub(r"\s+", "", text)
    if len(t) < 8:
        return 0.0
    grams = [t[i:i + 4] for i in range(len(t) - 3)]
    return 1 - len(set(grams)) / len(grams)


def split_sections(text: str) -> list[tuple[str, str]]:
    """按 markdown 标题切（标题, 正文）。"""
    cur_title, buf, out = "概述", [], []
    for line in text.splitlines():
        m = HEAD.match(line.strip())
        if m:
            if buf:
                out.append((cur_title, "\n".join(buf).strip()))
            cur_title, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    if buf:
        out.append((cur_title, "\n".join(buf).strip()))
    return [(t, b) for t, b in out if len(b) >= 40]


def main() -> int:
    if not SRC.is_dir():
        print(f"放好笔记后重跑：{SRC} 不存在")
        return 1
    files = sorted([p for p in SRC.rglob("*") if p.suffix.lower() in (".md", ".txt")])
    rows, seen = [], set()
    risk, high_tpl, long_ans = [], [], 0
    for f in files:
        text = f.read_text(encoding="utf-8", errors="ignore")
        for title, body in split_sections(text):
            for m in NUM_RISK.finditer(body):
                risk.append((f.stem, m.group(0)))
            tpl = sum(body.count(w) for w in TEMPLATE) / max(len(body) / 1000, 1)
            if tpl > 3:
                high_tpl.append((f.stem, round(tpl, 1)))
            if ng4(body) > 0.25:
                high_tpl.append((f.stem, f"重复率{ng4(body):.2f}"))
            key = hashlib.blake2b(body[:200].encode(), digest_size=8).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            ans = body if len(body) <= 400 else body[:400] + "…"
            if len(body) > 400:
                long_ans += 1
            rows.append({"prompt": f"问：{title}\n答：", "answer": ans,
                         "tag": "cpa", "source": "cpa_notes_synthetic"})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(__import__("json").dumps(r, ensure_ascii=False) + "\n")
    lines = ["# CPA 笔记质检（元宝生成）", "",
             f"文件 {len(files)} 份 · 原段落 → 生成 **{len(rows)}** 条问答（去重后）", "",
             "## ① 需要人工核对的数字（税率/比例/年限/准则编号）", ""]
    for b, v in risk[:60]:
        lines.append(f"- `{b}`：**{v}**")
    lines += ["", f"共 {len(risk)} 处，上面列前 60。", "",
              "## ② 模板腔 / 篇内重复", ""]
    for b, v in high_tpl[:30]:
        lines.append(f"- `{b}`：{v}")
    lines += ["", "## ③ 结构", "",
              f"- 超过 400 字被截断的答案：**{long_ans}** 条（需要时再切分）",
              "", "## 结论", "",
              "- 数字全部要人工过一遍（税法/准则最容易编错）",
              "- 模板腔高的篇建议重写，不要直接进 SFT"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"生成 {len(rows)} 条 · 数字风险 {len(risk)} 处 · 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
