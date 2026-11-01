# -*- coding: utf-8 -*-
"""把故事原稿切成**续写样本**（陈深 / 夜神月 那系列能在训练里"多看几遍"）。

为什么用"续写"形态：这些是**小说正文**，没有问答结构。硬套「问：这是啥？答：正文」会把
叙事文教成答题文；而 `请接着往下写。\n<前文>` → `<后续>` 这个形态**既保留文风，又不破坏
「问一句答一句、答完就停」的骨架** —— 而且原 SFT 语料里本来就有这种续写样本。

切法：每条取 `prefix`(180 字) 当题面、紧接的 `span`(320 字) 当答案，步长 `span`（不重叠答案、
但前文连续），这样"多看几遍"是**看不同位置**，不是把同一段复制 N 遍。

用法：
    python ops/recipes/_make_story_samples.py --raw D:\\my_projects\\_stories\\story_raw.json \\
        --out D:\\my_projects\\_stories\\story_samples.json --repeat 2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

PROMPTS = ["请接着往下写。", "接着写下去。", "继续这个故事。", "把下面这段接下去，保持同样的口吻。"]
#: 人设核心的几份排前面（重复时优先）
PERSONA_FIRST = ("陈深", "陈远", "夜神", "平行宇宙", "异步收敛", "拉尼亚凯亚")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", type=int, default=180)
    ap.add_argument("--span", type=int, default=320)
    ap.add_argument("--repeat", type=int, default=2, help="整块重复几遍（用户要求「多看几遍」）")
    ap.add_argument("--focus", default="陈深", help="主角：计数多于对手的文档加权")
    ap.add_argument("--focus-weight", type=float, default=1.5, help="主角为主的文档权重")
    ap.add_argument("--down-weight", type=float, default=0.2, help="夜神月/月神为主的文档权重")
    ap.add_argument("--seed", type=int, default=20261020)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    rows = json.loads(pathlib.Path(a.raw).read_text(encoding="utf-8"))
    rows.sort(key=lambda r: (not any(h in r["file"] for h in PERSONA_FIRST), -r["chars"]))

    samples, per_file = [], {}
    for r in rows:
        text = " ".join(r["text"].split())
        #: 按"主角 vs 对手"的出现次数定权重：陈深为主的加权、夜神月/月神为主的砍掉 80%
        focus_n = text.count(a.focus)
        other_n = text.count("夜神月") + text.count("月神")
        if other_n > focus_n:
            w = a.down_weight
            verdict = f"↓砍 ×{w:g}（夜神月 {other_n} > 陈深 {focus_n}）"
        else:
            w = a.focus_weight
            verdict = f"★加权 ×{w:g}（陈深 {focus_n} ≥ 夜神月 {other_n}）"
        chunks = []
        i = a.prefix
        while i + a.span <= len(text):
            chunks.append({"prompt": rng.choice(PROMPTS) + "\n" + text[i - a.prefix:i],
                           "answer": text[i:i + a.span], "src": r["file"]})
            i += a.span
        keep = max(1, round(len(chunks) * w)) if chunks else 0
        rng.shuffle(chunks)
        samples.extend(chunks[:keep])
        per_file[r["file"]] = (len(chunks), keep, verdict)

    print(f"切出 {len(samples)} 条（已按主角加权）：")
    for f, (n, keep, verdict) in per_file.items():
        print(f"  {f:34s} {n:>4d} → {keep:>4d}  {verdict}")

    #: 主角那几份**再额外多来一遍**（用户要求陈深这边的故事线多看几遍）
    persona = [s for s in samples if any(h in s["src"] for h in PERSONA_FIRST)]
    mix = samples * max(1, a.repeat) + persona
    rng.shuffle(mix)
    total_chars = sum(len(s["prompt"]) + len(s["answer"]) for s in mix)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": mix, "unique": len(samples),
                               "persona_unique": len(persona), "repeat": a.repeat},
                              ensure_ascii=False), encoding="utf-8")
    print(f"\n重复 {a.repeat} 遍 + 人设核心再多 1 遍 ⇒ {len(mix)} 条训练样本"
          f"（去重后才 {len(samples)} 条；人设核心 {len(persona)} 条）")
    print(f"  合计 {total_chars:,} 字符 ≈ {total_chars/1.5/1000:.0f}k token（含重复）→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
