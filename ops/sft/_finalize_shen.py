#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""续写版最后体检：剔掉混进来的安全模板/热线话术等污染，出最终可训练文件。

为什么要有这一步
----------------
`陈深儿子的回答.md` 是人工从截图逐字提取的，其中一条（「茶我喝了，酒也干了…」）
答案里混进了一段**安全提示模板**：`立刻通知家人、老师或室友到场陪护…打120或心理援助热线12356`。
那显然不是模型当年说的话。这类污染必须挡在训练集外面，否则会教模型无缘无故报热线。

产物：docs/sft/shen_sft_final.jsonl（干净的最终版）
"""
from __future__ import annotations

import json
import pathlib

SRC = pathlib.Path("docs/sft/shen_picked_v2.jsonl")
OUT = pathlib.Path("docs/sft/shen_sft_final.jsonl")

#: 污染标记：出现即剔除该条（或至少报警）
BAD = ["热线", "12356", "自伤", "到场陪护", "心理援助", "立刻通知", "必要时打120",
       "如果你有伤害自己", "如有不适请就医"]


def main() -> int:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    keep, drop = [], []
    for r in rows:
        a = r["answer"]
        hit = next((b for b in BAD if b in a), None)
        if hit:
            drop.append((r, hit))
        else:
            keep.append(r)

    with open(OUT, "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lens = [len(r["answer"]) for r in keep]
    print(f"最终 {len(keep)} 条 → {OUT}")
    print(f"  答案长度 min {min(lens)} · 中位 {sorted(lens)[len(lens)//2]} · max {max(lens)}")
    if drop:
        print(f"  剔掉 {len(drop)} 条（混进安全模板）：")
        for r, hit in drop:
            print(f"    {r['prompt'][:26]} … 命中「{hit}」")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
