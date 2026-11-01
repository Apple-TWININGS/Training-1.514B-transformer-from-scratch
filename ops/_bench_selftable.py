# -*- coding: utf-8 -*-
"""出最终表：六个模型 × （能力 9 维 + 格式约束 1 维）+ 两种总分。

能力维（strict，逐题判全部判据）：knowledge / reasoning / safety / agent / halluc /
                              eq / creative / code / fmt
约束维（format，只判结构：长度、分点、行数、JSON 结构）：全部带结构要求的题

用法：python ops/_bench_selftable.py --out docs/bench/最终表-六模型.md
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
sys.path.insert(0, str(R))

from research.bench_judge import (trained_qids,  # noqa: E402
    judge_format, judge_item, rates, report_dims, score_dim_eq, score_strict)

FILES = ["_bench200b_v3.jsonl", "_bench200b_v3_new4.jsonl", "_bench200b_v4_new4.jsonl",
         "_bench200b_v5_safety.jsonl", "_bench200b_v6_agent.jsonl", "_bench200b_v7_more.jsonl",
         "_bench_local_xlSFv3ctl.jsonl", "_bench_local_xlv11.jsonl"]


def load(models: list[str]) -> dict[str, dict[int, dict]]:
    recs: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    for f in FILES:
        p = G / f
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["model"] in models:
                recs[d["model"]].setdefault(d["qid"], d)
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--models", default="qwen08base,hunyuan-05b,xlv16,xlv17,xlSFv3ctl,xlv11")
    a = ap.parse_args()
    models = [m.strip() for m in a.models.split(",") if m.strip()]

    _trained = trained_qids()
    items = {it["id"]: it for it in json.loads(
        (R / "docs" / "bench" / "bench200.json").read_text(encoding="utf-8"))
             if it["id"] not in _trained}
    print(f"（已排除 {len(_trained)} 个训练过的题号）")
    recs = load(models)
    dims = report_dims()

    rows = []
    print(f'{"模型":<13}{"题数":>5}{"逐题平均":>10}{"维度等权":>10}{"格式约束":>10}' +
          "".join(f"{d[:9]:>11}" for d in dims))
    for m in models:
        rs = recs.get(m) or {}
        if not rs:
            print(f"{m:<13}  （没有产物）")
            continue
        ok, n = score_strict(items, rs)
        eq, _ = score_dim_eq(items, rs)
        fmt_ids = [q for q in rs if items[q].get("struct")]
        fmt_ok = sum(1 for q in fmt_ids
                     if judge_format(items[q], rs[q].get("text") or "",
                                     rs[q].get("stop_why") or "eos")["ok"])
        rmap = rates(items, rs)
        cells = [f"{rmap.get(d, (0, 0))[0]}/{rmap.get(d, (0, 0))[1]}" for d in dims]
        print(f"{m:<13}{n:>5}{ok / n * 100:>9.1f}%{eq:>9.1f}%{fmt_ok / len(fmt_ids) * 100:>9.1f}%" +
              "".join(f"{c:>11}" for c in cells))
        rows.append({"m": m, "n": n, "strict": f"{ok}/{n} · {ok / n * 100:.1f}%",
                     "dimeq": f"{eq:.1f}%",
                     "fmt": f"{fmt_ok}/{len(fmt_ids)} · {fmt_ok / len(fmt_ids) * 100:.1f}%",
                     "cells": cells})

    if a.out and rows:
        L = ["# 最终表：六个模型 · 能力 9 维 + 格式约束", "",
             "> 题库 `docs/bench/bench200.json`（**291 题**）· 判分 `research/bench_judge.py` · "
             "口径：上限 256 token · 硬禁 n-gram 只禁生成内部 · 判据 v2",
             "",
             "> **逐题平均** = 一题一票（历史口径）· **维度等权** = 九个能力维各算一次率再平均 · "
             "**格式约束** = 只判结构（长度/分点/行数/JSON），不看内容对不对",
             "", "| 模型 | 题数 | 逐题平均 | 维度等权 | 格式约束 | " +
             " | ".join(f"`{d}`" for d in dims) + " |",
             "|---" * (len(dims) + 5) + "|"]
        for r in rows:
            L.append(f'| `{r["m"]}` | {r["n"]} | {r["strict"]} | **{r["dimeq"]}** | {r["fmt"]} | '
                     + " | ".join(r["cells"]) + " |")
        pathlib.Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
        print(f"\n→ {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
