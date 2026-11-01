#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""修掉质量审查指出的三个硬问题，产出 `buckets_fixed/`。

针对的发现（`docs/sft/_quality_review.md`）
------------------------------------------
1. **U+FFFD / 控制字符**：`sft_notes` 175 条、`sft_debug` 2 条、`sft_code` 1 条 → 直接丢；
2. **硬截断切在半句**：`cont_persona` 409 条恰好 320 字、`sft_notes_bili` 62 条 /
   `sft_notes_html` 101 条恰好 1200 字（377/62/101 条结尾不是句末标点）
   → 统一改成**按句末标点截断**（。！？；…\n），截完仍超限就再退到下一个句末；
3. **`sft_kb_facts` 是表格型 QA**（24% 答案 <5 字、66% 答案重复串）
   → 不动内容，但给每行加 `"structural": "table_qa"`，并在报告里写明**不参与对话桶混训**。

产物
----
    docs/sft/buckets_fixed/<同名>.jsonl
    docs/sft/_fix_report.md
"""
from __future__ import annotations

import json
import pathlib
import re

SRC = pathlib.Path("docs/sft/buckets_dedup")
OUT = pathlib.Path("docs/sft/buckets_fixed")
REPORT = pathlib.Path("docs/sft/_fix_report.md")

BAD = re.compile(r"[\ufffd\u0000-\u0008\u000b\u000c\u000e-\u001f]")
SENT_END = "。！？；…!?;\n"

#: 每桶的答案字数上限（与当初生成时的截断值一致）
LIMITS = {"cont_persona": 320, "sft_notes_bili": 1200, "sft_notes_html": 1200}
DEFAULT_LIMIT = 1200


def cut_at_sentence(text: str, limit: int) -> tuple[str, bool]:
    """超过 limit 时，退回到 limit 之前最后一个句末标点；退不到就硬切。"""
    if len(text) <= limit:
        return text, False
    head = text[:limit]
    pos = max(head.rfind(ch) for ch in SENT_END)
    if pos >= limit // 3:          # 句末标点太靠前就不认（避免只剩一句话）
        return text[:pos + 1], True
    return head, True


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(SRC.glob("*.jsonl")):
        limit = LIMITS.get(p.stem, DEFAULT_LIMIT)
        kept, dropped_bad, cut = 0, 0, 0
        out_lines = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                dropped_bad += 1
                continue
            ans = str(d.get("answer") or "")
            q = str(d.get("prompt") or "")
            if not ans.strip() or BAD.search(ans) or BAD.search(q):
                dropped_bad += 1
                continue
            new_ans, was_cut = cut_at_sentence(ans, limit)
            if was_cut and new_ans != ans:
                cut += 1
                d["answer"] = new_ans
            if p.stem == "sft_kb_facts":
                d["structural"] = "table_qa"
            out_lines.append(json.dumps(d, ensure_ascii=False))
            kept += 1
        (OUT / p.name).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        rows.append((p.stem, kept + dropped_bad, kept, dropped_bad, cut))
        print(f"  {p.stem:<22}{kept + dropped_bad:>7,} → {kept:>7,} "
              f"（丢乱码 {dropped_bad}，句末重截 {cut}）")

    lines = ["# 三个硬问题的修复结果（2026-10-31）", "",
             "输入 `docs/sft/buckets_dedup/` → 输出 `docs/sft/buckets_fixed/`", "",
             "| 桶 | 原条数 | 保留 | 丢弃(乱码) | 句末重截 |", "|---|---|---|---|---|"]
    for name, n, k, bad, cut in rows:
        lines.append(f"| `{name}` | {n:,} | {k:,} | {bad} | {cut} |")
    lines += ["",
              "## 三条修复口径", "",
              "1. **乱码**：答案或题面里出现 U+FFFD / C0 控制字符 → 整条丢弃；",
              "2. **硬截断**：答案超过上限时，退回到上限之前**最后一个句末标点**"
              "（。！？；…换行）；退不到 limit/3 之后才硬切；",
              f"3. **表格型 QA**：`sft_kb_facts` 每行加 `structural: table_qa`，"
              "内容不动，但**不参与对话桶混训**。", "",
              "> 剩余的「低中文占比」类（debug 命令、notes 公式）**没有动**："
              "它们是形态问题不是错误，要靠改写而不是删除。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
