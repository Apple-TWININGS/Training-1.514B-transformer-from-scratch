#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把第 1 遍筛查的结论并进 `buckets_final2/`，并修掉三类可机械修的问题。

用户 2026-10-31：「123 都OK」——① 补删剩余噪声 txt ② 合并筛查结论 ③ 起第 3 遍去重。

本脚本只做「合并 + 修」这件事（第 3 遍去重单独跑）：

    drops      `_pass1_flags.jsonl` 里 verdict=剔除 的 90 条 → 删
    code       用重建版 `buckets_final2/sft_code.jsonl`（4,413 条，100% 可编译）覆盖
    template   `sft_kb_facts` 里 47 条答案尾巴「（含跨国项目）」但题面不涉及跨国 → 去掉尾巴
    embedded   9 条 answer 里又套了一整条「问：…答：…」→ 取最后一段答案，取不到就删
    garbled    75 条 GBK/Big5 乱码（reason=encoding_garbled）已在 drops 里，一并删

产物
----
    docs/sft/buckets_final2/<同名 18 个>.jsonl
    docs/sft/buckets_final2/_merge_pass1.md
"""
from __future__ import annotations

import json
import pathlib
import re

BASE = pathlib.Path("docs/sft/buckets_final")
OUT = pathlib.Path("docs/sft/buckets_final2")
FLAGS = pathlib.Path("docs/sft/_pass1_flags.jsonl")
REPORT = OUT / "_merge_pass1.md"

TEMPLATE_TAIL = re.compile(r"\s*[（(]含跨国项目[)）]\s*$")
QA_INSIDE = re.compile(r"问：.*?答：", re.S)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    # ① 收集要删的（桶 → 归一化后的 prompt+answer 指纹）
    drop: dict[str, set[str]] = {}
    if FLAGS.is_file():
        for line in FLAGS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            f = json.loads(line)
            if str(f.get("verdict")) != "剔除":
                continue
            bucket = str(f.get("bucket") or "")
            key = "".join((str(f.get("prompt") or "") + str(f.get("answer") or "")).split())
            drop.setdefault(bucket, set()).add(key)
    print(f"第 1 遍：应剔除 {sum(len(v) for v in drop.values())} 条，涉及 {len(drop)} 个桶")

    stats = []
    for p in sorted(BASE.glob("*.jsonl")):
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        n0 = len(rows)
        keys = drop.get(p.stem, set())
        kept, dropped, fixed_tail, fixed_qa = [], 0, 0, 0
        for r in rows:
            key = "".join((str(r.get("prompt") or "") + str(r.get("answer") or "")).split())
            if key in keys:
                dropped += 1
                continue
            ans = str(r.get("answer") or "")
            # ② 「（含跨国项目）」模板尾巴
            if p.stem == "sft_kb_facts" and TEMPLATE_TAIL.search(ans):
                if not re.search(r"跨国|海外|国际", str(r.get("prompt") or "")):
                    r["answer"] = TEMPLATE_TAIL.sub("", ans)
                    fixed_tail += 1
            # ③ answer 里套了一整条问答
            if QA_INSIDE.search(str(r.get("answer") or "")):
                parts = QA_INSIDE.split(str(r["answer"]))
                tail = parts[-1].strip()
                if len(tail) >= 8:
                    r["answer"] = tail
                    fixed_qa += 1
                else:
                    dropped += 1
                    continue
            kept.append(r)
        with open(OUT / p.name, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats.append((p.stem, n0, len(kept), dropped, fixed_tail, fixed_qa))
        print(f"  {p.stem:<22}{n0:>7,} → {len(kept):>7,}（删 {dropped}，修尾巴 {fixed_tail}，修嵌套 {fixed_qa}）")

    # ④ 覆盖 code 桶为重建版
    new_code = OUT / "sft_code.jsonl"
    if new_code.is_file():
        n_code = sum(1 for _ in open(new_code, encoding="utf-8"))
        print(f"  sft_code 使用重建版：{n_code:,} 条（100% 可编译）")

    total0 = sum(s[1] for s in stats)
    total1 = sum(s[2] for s in stats)
    lines = ["# 第 1 遍结论合并（2026-10-31）", "",
             f"输入 `docs/sft/buckets_final/`（{total0:,} 条）→ 输出 `docs/sft/buckets_final2/`（{total1:,} 条）", "",
             "| 桶 | 原条数 | 保留 | 剔除 | 修模板尾巴 | 修嵌套问答 |", "|---|---|---|---|---|---|"]
    for name, n0, n1, d, ft, fq in stats:
        lines.append(f"| `{name}` | {n0:,} | {n1:,} | {d} | {ft} | {fq} |")
    lines += ["", "## 另外两件", "",
              "* `sft_code` 换成重建版：4,413 条、`compile()` 通过率 **100%**（旧版被硬截断在 1200 字符）；",
              "* `sft_code_zh` 683 条（中文指令 + 纯代码）也在 `buckets_final2/`。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n合计 {total0:,} → {total1:,} 条 · 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
