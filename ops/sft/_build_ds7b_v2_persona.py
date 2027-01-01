#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Assemble 陈深-7B v2 persona rows: n336_s16 (李晓→月小桃 on romance rows; 5 夜神月-mainline rows dropped) + new lore pack.

n336_s16 used 李晓 as 陈深's wife/mother of 陈臣 (97 rows). The newer lore docs (2026-12-09)
renamed her to 月小桃; 李晓 remains only as the classmate/friend in the 拉尼亚凯亚 timeline.
Romance rows are detected by keywords (妻子/陈臣/结婚/心动/表白/故宫/妈妈/喜欢/晓晓) and renamed.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
N336 = ROOT / "docs/sft/n336_s16.json"
LORE = ROOT / "docs/sft/ds7b_v2_lore_chenshen_20270101.jsonl"
OUT = ROOT / "docs/sft/ds7b_v2_persona_20270101.jsonl"
ROMANCE = ["妻子", "陈臣", "结婚", "心动", "表白", "故宫", "妈妈", "喜欢", "晓晓", "老婆", "爱人"]
#: 现实朋友的名字不进公开仓库/训练集；含这名字的 n336 行（夜神月主线）直接剔除。
PLACEHOLDER_NAME = "陈" + "久" * 2


def main():
    base = json.loads(N336.read_text(encoding="utf-8"))["sft"]
    lore = [json.loads(l) for l in LORE.read_text(encoding="utf-8").splitlines() if l.strip()]
    out, renamed, kept_li, dropped = [], 0, 0, 0
    for r in base:
        p, a = r["prompt"], r["answer"]
        blob = p + a
        if PLACEHOLDER_NAME in blob:
            dropped += 1
            continue
        if "李晓" in blob:
            if any(k in blob for k in ROMANCE):
                p = p.replace("李晓", "月小桃").replace("晓晓", "小桃")
                a = a.replace("李晓", "月小桃").replace("晓晓", "小桃")
                renamed += 1
                src = "n336_s16 (李晓→月小桃)"
            else:
                kept_li += 1
                src = "n336_s16 (李晓=朋友, kept)"
        else:
            src = "n336_s16"
        out.append({"prompt": p, "answer": a, "tag": "persona_v2", "kind": r.get("kind"), "source": src})
    for r in lore:
        out.append(dict(r))
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("persona rows", len(out), "| renamed 李晓→月小桃:", renamed, "| kept 李晓 as friend:", kept_li,
          "| dropped:", dropped, "| lore rows:", len(lore), "->", OUT)
    print("rows still mentioning 李晓:", sum(1 for r in out if "李晓" in r["prompt"] + r["answer"]))
    print("rows mentioning 月小桃:", sum(1 for r in out if "月小桃" in r["prompt"] + r["answer"]))


if __name__ == "__main__":
    main()
