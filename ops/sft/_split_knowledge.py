#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把百科式长答从「人设集」里拆出去，另存知识集，并给一份小模型版简化答案。

用户口径（2026-10-30）：「光芯片那条是百科的，可以拆分 也可以简化。短于25字不要紧 因为他是个小模型」。
所以：
    · 人设集（shen_persona.jsonl）：只留短句人设那 33 条 —— 小模型就该这么说话；
    · 知识集（shen_knowledge.jsonl）：#10 递归、#15 光芯片这两条百科长答，
      每条同时给 `answer_long`（用户原文）和 `answer_short`（我按 500M 口吻简化的一句话），
      训练时按阶段选：base/mid 用短的，知识注入用长的。

产物
----
    docs/sft/shen_persona.jsonl
    docs/sft/shen_knowledge.jsonl
"""
from __future__ import annotations

import json
import pathlib

SRC = pathlib.Path("docs/sft/shen_sft_final_v2.jsonl")
PERSONA = pathlib.Path("docs/sft/shen_persona.jsonl")
KNOW = pathlib.Path("docs/sft/shen_knowledge.jsonl")

#: 被判定为「百科式」的条目（review_index）
KNOW_IDX = {10, 15}

#: 我按小模型口吻写的简化版（保留原意，压到 40 字上下，短句、不用英文缩写）
SHORT = {
    10: "递归就是函数自己调自己，得有个停的地方。回家吃饭没有停的地方，明天还得再回一次。",
    15: "光芯片是用光传数据，不靠电跑。快，省电，就是贵。我们现在还是先堆显卡。",
}


def main() -> int:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    persona, know = [], []
    for r in rows:
        idx = r["_meta"].get("review_index")
        if idx in KNOW_IDX:
            know.append({
                "prompt": r["prompt"],
                "answer_long": r["answer"],
                "answer_short": SHORT.get(idx, ""),
                #: 2026-10-30 用户备注：「是百科上的」——长答是他从**百科**贴过来的摘抄，
                #: 不是模型当年的输出。所以训练默认用 `answer_short`（我按 500M 口吻重写的），
                #: `answer_long` 只作参考/对照，避免把百科原文整段塞进 SFT 变成背诵。
                "source": "百科摘抄（用户贴的，非模型输出）",
                "recommend": "answer_short",
                "_meta": {**r["_meta"], "kind": "知识（百科式长答）", "review_index": idx},
            })
        else:
            persona.append(r)

    PERSONA.parent.mkdir(parents=True, exist_ok=True)
    with open(PERSONA, "w", encoding="utf-8") as f:
        for r in persona:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(KNOW, "w", encoding="utf-8") as f:
        for r in know:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    L = [len(r["answer"]) for r in persona]
    print(f"人设集 {len(persona)} 条 → {PERSONA}")
    print(f"  长度 min {min(L)} · 中位 {sorted(L)[len(L)//2]} · max {max(L)}")
    print(f"知识集 {len(know)} 条 → {KNOW}")
    for r in know:
        print(f"  [{r['_meta']['review_index']}] 长 {len(r['answer_long'])} 字 / 短 {len(r['answer_short'])} 字")
        print(f"      题：{r['prompt'].replace(chr(10), ' ')[:40]}")
        print(f"      短答：{r['answer_short']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
