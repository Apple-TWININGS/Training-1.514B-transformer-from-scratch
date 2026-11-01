#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""算「S16 已经训过的题」在 5 个臂里占多少，并生成剔除后的 B 线数据。

用户 2026-10-31：「你想在 S16 上面加步数也是可以的？但 SFT 会有和 S16 的是重复的」

事实基础
--------
`checkpoints/m500l/M500L_S16.pt` 的 meta 写着 `posttrain: {sft_samples: 1512, steps: 1000, lr: 3e-6}`，
而本机 `docs/sft/n336_s16.json` 正好 **1,512** 条 —— 也就是 S16 那一轮 SFT 用的就是它。
所以「从 S16 续训」时必须把这些题剔除，否则同一批题被看第二遍（L4 那轮已证明：只提记忆、不提泛化）。

产物
----
    D:\\_a800_pack\\arms_s16gap\\arm{1..5}.json   S16 题面剔除后的累积臂数据
    docs/sft/_s16_overlap.md                    每臂重叠条数与比例
"""
from __future__ import annotations

import json
import pathlib

D = pathlib.Path("docs/sft")
ARMS = pathlib.Path(r"docs\sft\arms\arms")
OUT = pathlib.Path(r"docs\sft\arms\arms_s16gap")
REPORT = D / "_s16_overlap.md"


def norm(s: str) -> str:
    return "".join(str(s).split())


def main() -> int:
    s16 = json.loads((D / "n336_s16.json").read_text(encoding="utf-8"))["sft"]
    s16_keys = {norm(r["prompt"]) for r in s16}
    print(f"S16 训过的题：{len(s16_keys):,} 个题面")

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(1, 6):
        p = ARMS / f"arm{i}.json"
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))["sft"]
        kept = [r for r in data if norm(r["prompt"]) not in s16_keys]
        dropped = len(data) - len(kept)
        (OUT / f"arm{i}.json").write_text(
            json.dumps({"sft": kept}, ensure_ascii=False), encoding="utf-8")
        rows.append((i, len(data), dropped, len(kept), dropped / max(len(data), 1)))
        print(f"  arm{i}: {len(data):,} → {len(kept):,}（剔除 {dropped:,}，"
              f"{dropped / max(len(data), 1):.1%}）")

    lines = ["# 与 S16 已训题的重叠", "",
             f"S16 的 SFT 数据 = `docs/sft/n336_s16.json`（{len(s16):,} 条，与 checkpoint meta 的 "
             "`sft_samples: 1512` 对上）。", "",
             "| 臂 | 原条数 | 与 S16 重叠 | 剔除后 | 重叠率 |", "|---|---|---|---|---|"]
    for i, n, d, k, r in rows:
        lines.append(f"| arm{i} | {n:,} | {d:,} | {k:,} | {r:.1%} |")
    lines += ["", "> 从 S16 续训时**必须**用 `arms_s16gap/`，否则同一批题看第二遍——"
              "L4 那轮已经证明这只会提记忆、不提泛化（核心 300 涨 10，未见过 201 题反降 1）。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {OUT} · 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
