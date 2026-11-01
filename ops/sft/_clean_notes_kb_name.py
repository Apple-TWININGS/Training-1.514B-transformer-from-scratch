#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""清掉上游 `notes_kb.jsonl`（学堂在线转换产物）里的 `夜神月`。

用户 2026-10-31：「我是说学堂在线里面有很多夜神月」

为什么要改上游
--------------
`docs/sft/notes_kb.jsonl` 是 1,612 条学堂在线笔记/问答，其中 **143 条含 `夜神月`**
（那是学员本人的昵称，被写进了对话里）。最终桶 `buckets_final4/sft_notes` 已经清过，
但**上游不清，下次重建又会带回来**。

处理方式：**替换而不是删行** —— 把 `夜神月` 换成 `同学`，内容保留。
若题面因此变得无意义（只剩「你好，同学」这种），整条删掉。
"""
from __future__ import annotations

import json
import pathlib

SRC = pathlib.Path("docs/sft/notes_kb.jsonl")
BAK = pathlib.Path("docs/sft/notes_kb.jsonl.bak-nightmoon")
NAME = "夜神月"


def main() -> int:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not BAK.is_file():
        BAK.write_text(SRC.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"原文件已备份 → {BAK.name}")

    kept, replaced, dropped = [], 0, 0
    for r in rows:
        blob = json.dumps(r, ensure_ascii=False)
        if NAME not in blob:
            kept.append(r)
            continue
        q = str(r.get("prompt") or "").replace(NAME, "同学")
        a = str(r.get("answer") or "").replace(NAME, "同学")
        # 题面里除了称呼没有别的内容 → 整条没价值
        if len(q.replace("问：", "").replace("答：", "").strip(" ，。！？同学你好")) < 4:
            dropped += 1
            continue
        r["prompt"], r["answer"] = q, a
        kept.append(r)
        replaced += 1

    with open(SRC, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"notes_kb: {len(rows):,} → {len(kept):,}（替换名 {replaced} · 删空壳 {dropped}）")
    left = sum(1 for r in kept if NAME in json.dumps(r, ensure_ascii=False))
    print(f"复核：仍含「{NAME}」{left} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
