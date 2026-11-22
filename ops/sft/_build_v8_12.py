# -*- coding: utf-8 -*-
"""v8.12 = v8.11（蒸馏主体）+ 精选人设 + 小说对话切片。

为什么加：人设是**对话脚手架**（第一人称、情绪、关系称呼），250M/S16 的"人情味"来自它。
v8.10 一刀切删掉后书信 2/30 → 1/30，说明删过头了。这次按「能教说话」重新筛过再加回来。

构成：
  · base：v8_11.jsonl（293,340 条，蒸馏主体 267,822）
  · persona_curated：精选人设 1,491 × 3 = 4,473（≈1.5%，只做风格调味）
  · novel_slice：小说人物对话里「短、有来有回」的 5,000 条（不要旁白、不要戏剧腔长句）

用法：python ops/sft/_build_v8_12.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

BASE = pathlib.Path("/root/autodl-tmp/sft/v8_11.jsonl")
PERSONA = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/故事人设-20261122.jsonl")
NOVEL = pathlib.Path("/root/autodl-tmp/sft/novel_dialog.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_12.jsonl")

PERSONA_X = 1          #: 5,932 条人设语料已经是全量，不再复制
NOVEL_CAP = 5_000
FACT = re.compile(r"千亿参数|万卡集群|白天是\s*DeepSeek|1\.2\s*亿台设备|3\.8\s*亿款应用")
NARR = re.compile(r"「[^」]{20,}」|旁白|他说着|她说着")
CJK = re.compile(r"[\u4e00-\u9fff]")


def load(p: pathlib.Path) -> list[dict]:
    if not p.is_file():
        print(f"  ⚠️ 缺 {p}")
        return []
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def main() -> None:
    seen: set[str] = set()
    out: list[dict] = []

    def add(rows: list[dict], name: str, cap: int | None = None) -> None:
        n = 0
        for r in rows:
            if cap is not None and n >= cap:
                break
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if len(q) < 2 or len(a) < 2 or FACT.search(q + a):
                continue
            h = hashlib.sha1(q.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            out.append({"prompt": q, "answer": a, "tag": str(r.get("tag") or name)})
            n += 1
        print(f"  {name:20s} {n:>7d}")

    add(load(BASE), "base_v811")
    add(load(PERSONA) * PERSONA_X, "persona_curated")

    #: 小说对话：只要「短、有来有回、非旁白」的，情绪/关系浓度高的那种
    novel = []
    for r in load(NOVEL):
        a = str(r.get("answer") or "")
        q = str(r.get("prompt") or "")
        if not (6 <= len(a) <= 120):
            continue
        if NARR.search(a) or NARR.search(q):
            continue
        if not any(k in (q + a) for k in ("我", "你")):
            continue
        if len(CJK.findall(q + a)) / max(len(q + a), 1) < 0.7:
            continue
        novel.append(r)
    print(f"  小说候选（过滤后）{len(novel):,}")
    add(novel, "novel_slice", cap=NOVEL_CAP)

    toks = sum(len(str(r["prompt"])) + len(str(r["answer"])) for r in out) / 1.6
    print(f"\n合计 {len(out):,} 条 · 估算 {toks/1e6:.0f}M token · 打包 1 遍 = {int(toks/(8*1024)):,} 步")
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    print(f"→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")


if __name__ == "__main__":
    main()
