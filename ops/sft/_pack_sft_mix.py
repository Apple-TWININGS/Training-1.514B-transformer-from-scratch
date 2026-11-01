#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按「桶 + 目标占比」重采样，产出可直接喂训练的 SFT 混合包。

⚠️ 旧版同名脚本只打包「人设 33 条 + 知识 2 条」成 `n336_shen35.json`，早已不用。
现在桶有 17 个，必须**按 token 占比**配，否则又会回到「code 占 39%」那种偏科。

目标占比（按 token，2026-10-31 定）
----------------------------------
    知识打底 50%   notes_html 18 · kb_baike 12 · kb_facts 10 · notes 8 · notes_bili 2
    能力     28%   code 20 · debug 8
    语气      9%   persona 5 · creative 3 · persona_home 1
    生活/地域 7%   life_kb 6 · recipe 1
    领域知识  4%   med 2 · psy 2
    格式      2%   tool 2

`repeat` 的含义
---------------
每条在训练里平均被采样几次。>1 表示数据不够、靠重复凑比例（人设桶会明显偏高，
这是故意的：语气锚点靠重复，不靠加数据）；<1 表示要抽样。

用法
----
    python ops/sft/_pack_sft_mix.py --target-tokens 5000000
    python ops/sft/_pack_sft_mix.py --target-tokens 5000000 --materialize
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

BUCKETS = pathlib.Path("docs/sft/buckets")
OUT = pathlib.Path("docs/sft/sft_mix_500m.jsonl")
PLAN = pathlib.Path("docs/sft/sft_mix_500m.plan.md")

GROUPS: dict[str, dict] = {
    "knowledge": {"share": 0.50,
                  "members": {"sft_notes_html": 0.36, "sft_kb_baike": 0.24,
                              "sft_kb_facts": 0.20, "sft_notes": 0.16, "sft_notes_bili": 0.04}},
    "capability": {"share": 0.28, "members": {"sft_code": 0.714, "sft_debug": 0.286}},
    "voice": {"share": 0.09, "members": {"sft_persona": 0.56, "sft_creative": 0.33,
                                         "sft_persona_home": 0.11}},
    "life": {"share": 0.07, "members": {"sft_life_kb_gen": 0.857, "sft_recipe": 0.143}},
    "domain": {"share": 0.04, "members": {"sft_kb_med": 0.5, "sft_kb_psy": 0.5}},
    "format": {"share": 0.02, "members": {"sft_tool": 1.0}},
}


def load(name: str) -> list[dict]:
    p = BUCKETS / f"{name}.jsonl"
    if not p.is_file():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=5_000_000)
    ap.add_argument("--materialize", action="store_true",
                    help="把 repeat 展开成真实的重复行（文件会变大）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    stats, out_rows = [], []
    for gname, g in GROUPS.items():
        g_tokens = args.target_tokens * g["share"]
        for bucket, w in g["members"].items():
            rows = load(bucket)
            if not rows:
                stats.append({"bucket": bucket, "group": gname, "rows": 0,
                              "tokens": 0, "want": int(g_tokens * w), "repeat": None})
                continue
            tok = sum(len(r["answer"]) for r in rows) / 1.6
            want = int(g_tokens * w)
            #: ⚠️ repeat 不能夹到 >=1：code 有 2.42M token 但目标只有 1.0M，
            #: 夹成 1.0 就等于「整桶全要」，配比立刻失真（第一版就是这么错的）。
            repeat = want / max(tok, 1)
            stats.append({"bucket": bucket, "group": gname, "rows": len(rows),
                          "tokens": int(tok), "want": want, "repeat": round(repeat, 2)})
            if args.materialize:
                #: 物化：repeat>1 → 每条复制；repeat<1 → 随机下采样，实打实命中目标 token
                if repeat >= 1:
                    base = int(repeat)
                    frac = repeat - base
                    for r in rows:
                        copies = base + (1 if rng.random() < frac else 0)
                        for k in range(copies):
                            out_rows.append({"prompt": r["prompt"], "answer": r["answer"],
                                             "bucket": bucket, "group": gname, "copy": k})
                else:
                    keep = max(1, int(round(len(rows) * repeat)))
                    for r in rng.sample(rows, keep):
                        out_rows.append({"prompt": r["prompt"], "answer": r["answer"],
                                         "bucket": bucket, "group": gname, "copy": 0})
            else:
                for r in rows:
                    out_rows.append({"prompt": r["prompt"], "answer": r["answer"],
                                     "bucket": bucket, "group": gname,
                                     "repeat": round(repeat, 3)})

    rng.shuffle(out_rows)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_want = sum(s["want"] for s in stats)
    lines = ["# SFT 混合配方（500M）", "",
             f"目标 {args.target_tokens:,} token · 输出 `{OUT.name}` · "
             f"{'已物化重复' if args.materialize else '按 repeat 加权采样'}",
             "", f"配比合计 {total_want:,} token", "",
             "| 桶 | 组 | 条数 | 现有 token | 目标 token | repeat |", "|---|---|---|---|---|---|"]
    for s in sorted(stats, key=lambda x: -x["want"]):
        lines.append(f"| `{s['bucket']}` | {s['group']} | {s['rows']:,} | {s['tokens']:,} | "
                     f"{s['want']:,} | {s['repeat']} |")
    lines += ["", "> `repeat` = 该桶每条平均被采样次数。人设桶 repeat 偏高是**故意**的："
              "语气锚点靠重复，不靠加数据。"]
    PLAN.write_text("\n".join(lines), encoding="utf-8")

    print(f"输出 {OUT}（{len(out_rows):,} 行）")
    for s in sorted(stats, key=lambda x: -x["want"])[:9]:
        print(f"  {s['bucket']:<20}{s['rows']:>6,} 条  {s['tokens']:>9,} tok → "
              f"目标 {s['want']:>9,}  repeat {s['repeat']}")
    print(f"  配方 {PLAN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
