#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 master_sft 拆回**用途分桶**，并挑出「续写类」那些根本不该当 SFT 的样本。

为什么上一版是错的（用户 2026-10-31：「这个 SFT 绝对是不对的」）
-------------------------------------------------------------
1. **把续写当问答**：`persona_life` 里 951 条几乎全是
   `问：继续这个故事。<半句话>` → `答：<接着写>`。这是**预训练式的续写数据**，
   拿去 SFT 只会教模型学会「接着你的话往下编」，而不是回答问题。
2. **声音冲突**：LeetCode 的答案是纯代码（没有 `问/答` 包裹）、学堂笔记是
   `讲讲「X」` 的百科段落、故障排查是【问题】【报错】【回答】三段式、人设是陈深口吻。
   四套格式塞一个文件，训出来的是**混合人格**，谁都不像。
3. 正确做法是**按用途分桶 + 分阶段训**，每个桶自己的格式、自己的步数、自己的比例。

产物（都在 docs/sft/buckets/）
------------------------------
    sft_persona.jsonl     真·人设问答（陈深口吻，问/答）
    sft_code.jsonl        LeetCode（只给代码）
    sft_debug.jsonl       故障排查（【问题】【报错】【回答】）
    sft_notes.jsonl       学堂笔记（讲讲「X」）
    sft_tool.jsonl        工具调用 / JSON（R9）
    sft_creative.jsonl    情绪回应（S11）
    cont_persona.jsonl    **续写类**：不进 SFT，归预训练/mid 期的长文数据
    _buckets.md           每桶条数、长度、建议比例
"""
from __future__ import annotations

import collections
import json
import pathlib
import re

SRC = pathlib.Path("docs/sft/master_sft.jsonl")
OUT = pathlib.Path("docs/sft/buckets")
REPORT = OUT / "_buckets.md"

#: 续写类题的判据（出现即不是 SFT）——这些题面都是「接着写」而非「请回答」
CONT_RE = re.compile(r"继续这个故事|接着写|接下去|往下写|接着往下|保持同样的口吻|续写")

#: tag → 目标桶
BUCKET_OF = {
    "persona": "sft_persona",
    "persona_story": "sft_persona",
    "persona_identity": "sft_persona",
    "persona_life": "sft_persona",      # 会被 CONT_RE 再筛一遍
    "code": "sft_code",
    "debug": "sft_debug",
    "notes": "sft_notes",
    "tool": "sft_tool",
    "creative": "sft_creative",
    "knowledge": "sft_notes",
}

#: 建议训练比例（按 token 算，不是按条数）——人设靠比例抬，不靠条数堆
SUGGEST = {
    "sft_persona": "6–10%（小模型人格锚点，重复采样，别加条数）",
    "sft_code": "25–35%（只给代码，别混解释）",
    "sft_debug": "15–20%（结构化排障，格式最固定）",
    "sft_notes": "20–25%（知识注入主体）",
    "sft_tool": "8–12%（严格 JSON，训格式）",
    "sft_creative": "5–8%（情绪回应，跟人设同源）",
    "cont_persona": "**不进 SFT**；给 mid/decay 阶段当长文续写数据",
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    buckets: dict[str, list[dict]] = collections.defaultdict(list)
    moved = 0
    for r in rows:
        b = BUCKET_OF.get(r["tag"], "sft_notes")
        # 续写类一律从 SFT 桶挪走
        if CONT_RE.search(r["prompt"]):
            buckets["cont_persona"].append({**r, "reason": "续写类（非问答）"})
            moved += 1
            continue
        buckets[b].append(r)

    for name, items in buckets.items():
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lines = ["# SFT 分桶（2026-10-31 重构）", "",
             f"来源 `master_sft.jsonl`（{len(rows):,} 条）。"
             f"其中 **{moved} 条是续写类**，已从 SFT 里剔除 → `cont_persona.jsonl`。", "",
             "| 桶 | 条数 | 长度中位 | 建议训练占比 |", "|---|---|---|---|"]
    for name in sorted(buckets, key=lambda n: -len(buckets[n])):
        items = buckets[name]
        L = sorted(len(r["answer"]) for r in items)
        med = L[len(L) // 2] if L else 0
        lines.append(f"| `{name}` | {len(items):,} | {med} | {SUGGEST.get(name, '')} |")
    lines += ["", "## 为什么要分桶（上一版错在哪）", "",
              "1. **续写 ≠ 问答**：`问：继续这个故事。<半句>` → `答：<接着写>` 是预训练数据，"
              "拿去 SFT 会教模型「接着你的话往下编」。",
              "2. **声音冲突**：LeetCode 纯代码、笔记是百科段落、排障是三段式、人设是陈深口吻，"
              "混一个文件训出来是混合人格。",
              "3. **比例失控**：上一版 master 里 code 占 41.6%，人设只有 0.3% —— 那不是人设模型，是代码模型。",
              "", "## 建议的训练顺序", "",
              "1. 先 `sft_notes` + `sft_code` + `sft_debug` 打底（能力）；",
              "2. 再 `sft_persona` + `sft_creative` 小比例混入（语气，6–10%）；",
              "3. `sft_tool` 单独一轮（格式最脆，别跟别的混）；",
              "4. `cont_persona` 只给 mid/decay 阶段做长文续写，不进 SFT。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    print(f"拆成 {len(buckets)} 桶 → {OUT}")
    for name in sorted(buckets, key=lambda n: -len(buckets[n])):
        print(f"  {name:<16}{len(buckets[name]):>6,} 条")
    print(f"  续写类剔除 {moved} 条（→ cont_persona）")
    print(f"  说明 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
