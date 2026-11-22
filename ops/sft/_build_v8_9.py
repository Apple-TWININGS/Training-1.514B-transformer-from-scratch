# -*- coding: utf-8 -*-
"""v8.9（2026-11-22）：目标从「考卷分」改成「像个样地回答，5–8 句」。

在 v8.8（275,158 条）基础上：
    ① 文书块上采样到 ~4%（v8.8 只有 1.07%，书信 30 全灭）
    ② 任务类超短答（<40 字且非口语/非寒暄）砍一半，避免「一句话答题」的惯性
    ③ 加北京扩展 140 条 ×7
    ④ 答案过长的（>12 句）再砍一半，让体量集中在 3–8 句
"""
from __future__ import annotations

import collections
import json
import pathlib
import random
import re

SRC = pathlib.Path("/root/autodl-tmp/sft/v8_8.jsonl")
EXTRA_BJ = pathlib.Path("/root/autodl-tmp/sft/beijing_extra2.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_9.jsonl")
DOC_TARGET_SHARE = 0.04
SENT = re.compile(r"[^。！？!?]+[。！？!?]?")
KEEP_SHORT_TAGS = ("chat", "greeting", "smalltalk", "eq", "gold_eq", "pii_refuse", "chat_patch")


def n_sent(t: str) -> int:
    return len([s for s in SENT.findall(str(t or "")) if s.strip()])


def main() -> None:
    rnd = random.Random(20261122)
    rows = []
    for line in SRC.open(encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    print(f"v8.8 {len(rows):,} 条")

    #: ① 文书块抽出来
    docs = [r for r in rows if str(r.get("tag") or "").startswith("doc_write")]
    rest = [r for r in rows if not str(r.get("tag") or "").startswith("doc_write")]
    print(f"文书 {len(docs):,} 条")

    #: ② 超短答下采样（任务型 + 口语块都砍一半）
    kept, dropped_short = [], 0
    for r in rest:
        a = str(r.get("answer") or "")
        tag = str(r.get("tag") or "")
        if tag.startswith(KEEP_SHORT_TAGS):
            if len(a) < 30 and rnd.random() < 0.5:      #: 口语块超短句也砍半
                dropped_short += 1
                continue
        elif len(a) < 40 and rnd.random() < 0.5:
            dropped_short += 1
            continue
        if n_sent(a) > 12 and rnd.random() < 0.5:
            dropped_short += 1
            continue
        kept.append(r)
    print(f"砍超短/超长 {dropped_short:,} 条 → 剩 {len(kept):,}")

    #: ②b 美食块（本地语料转的 216 条 ×3）
    food = []
    fp = pathlib.Path("/root/autodl-tmp/sft/food_extra.jsonl")
    if fp.exists():
        for line in fp.open(encoding="utf-8"):
            line = line.strip()
            if line:
                food.append(json.loads(line))
        food = food * 3
    print(f"美食块 {len(food):,} 条")

    #: ②c 小说人物对话（002 抽的 4.8 万对，取 2 万 ×2）
    novel = []
    np_ = pathlib.Path("/root/autodl-tmp/sft/novel_dialog.jsonl")
    if np_.exists():
        for line in np_.open(encoding="utf-8"):
            line = line.strip()
            if line:
                novel.append(json.loads(line))
        novel = novel[:20_000] * 2
    print(f"小说对话 {len(novel):,} 条")

    #: ③ 北京扩展
    extra = []
    if EXTRA_BJ.exists():
        for line in EXTRA_BJ.open(encoding="utf-8"):
            line = line.strip()
            if line:
                extra.append(json.loads(line))
        extra = extra * 7
    print(f"北京扩展 {len(extra):,} 条")

    #: ④ 文书补齐到 4%
    base_n = len(kept) + len(extra)
    need = int(base_n * DOC_TARGET_SHARE / (1 - DOC_TARGET_SHARE))
    rep = max(1, need // max(1, len(docs)))
    doc_rows = docs * rep
    print(f"文书 ×{rep} = {len(doc_rows):,} 条（目标 {DOC_TARGET_SHARE:.0%}）")

    out = kept + extra + food + novel + doc_rows
    rnd.shuffle(out)
    sent = sorted(n_sent(r.get("answer")) for r in out)
    L = sorted(len(str(r.get("answer") or "")) for r in out)
    toks = sum(len(str(r.get("prompt") or r.get("answer") or "")) for r in out) / 1.6
    steps = int(toks * 1.2 / (8 * 1024))
    doc_share = len(doc_rows) / len(out)
    print(f"\n合计 {len(out):,} 条 · 文书占比 {doc_share:.1%}")
    print(f"句数 中位 {sent[len(sent)//2]} · 5–8 句 {sum(1 for x in sent if 5 <= x <= 8)/len(sent):.1%}"
          f" · 1–2 句 {sum(1 for x in sent if x <= 2)/len(sent):.1%}")
    print(f"答案中位 {L[len(L)//2]} 字 · 估算 {toks/1e6:.0f}M token · 步数 {steps:,}")
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    print(f"→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")


if __name__ == "__main__":
    main()
