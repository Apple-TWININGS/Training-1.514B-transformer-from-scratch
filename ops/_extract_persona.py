# -*- coding: utf-8 -*-
"""从大 SFT 语料里把**陈深 / 夜神月 那一批故事样本**抽出来，单独成块，便于加权重复。

为什么单独抽：用户要求「陈深和夜神月的故事系列要在，字数不多就多看几遍」。
这些样本埋在 `sft-qa5-v4xl.json`（229,789 行、6260 万字符）里，混在整锅料中被采样的概率很低
（比如 1900 条里只随机到十几条）⇒ 需要在配比阶段**显式上采样**，而不是指望随机。

产物：`_lesson9/persona_story.json`（去重后的样本 + 统计），供 SFT 阶段按倍数重复。

用法（在盒子上跑）：
    python3 ops/_extract_persona.py --src /root/autodl-tmp/sft250m/sft-qa5-v4xl.json \
        --out /root/autodl-tmp/_lesson9/persona_story.json
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

#: 人设线里出现过的名字（`bench_judge.NAMES` 用的同一批）
NAMES = ("陈深", "月神", "夜神月", "老姚", "陈晨", "梁总")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/root/autodl-tmp/sft250m/sft-qa5-v4xl.json")
    ap.add_argument("--out", default="/root/autodl-tmp/_lesson9/persona_story.json")
    ap.add_argument("--max-chars", type=int, default=1200,
                    help="超长的单条截断到这么多字符（防个别长文把配比吃掉）")
    a = ap.parse_args()

    data = json.loads(pathlib.Path(a.src).read_text(encoding="utf-8"))
    rows = data.get("sft") or data
    print(f"源 {a.src}：{len(rows):,} 条")

    keep, seen = [], set()
    hits = collections.Counter()
    for r in rows:
        q = r.get("prompt") or r.get("q") or ""
        ans = r.get("answer") or r.get("a") or ""
        hit = [n for n in NAMES if n in q or n in ans]
        if not hit:
            continue
        for n in hit:
            hits[n] += 1
        key = (q, ans)
        if key in seen:
            continue
        seen.add(key)
        if len(ans) > a.max_chars:
            ans = ans[: a.max_chars]
        keep.append({"prompt": q, "answer": ans})

    print(f"命中名字的样本 {sum(1 for _ in keep):,} 条（去重后）；名字出现次数：{dict(hits)}")
    total_chars = sum(len(r["prompt"]) + len(r["answer"]) for r in keep)
    print(f"合计 {total_chars:,} 字符 · 平均每条 {(total_chars / max(1, len(keep))):.0f} 字符")

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": keep, "names": list(NAMES)}, ensure_ascii=False),
                   encoding="utf-8")
    print(f"→ {out}（{out.stat().st_size/1024:.0f} KB）")

    print("\n--- 抽样 3 条 ---")
    for r in keep[:3]:
        print("Q:", r["prompt"][:90].replace("\n", " ⏎ "))
        print("A:", r["answer"][:160].replace("\n", " ⏎ "), "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
