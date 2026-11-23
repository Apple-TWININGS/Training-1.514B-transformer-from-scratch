# -*- coding: utf-8 -*-
"""修两道坏题（2026-11-23b）：不删题，改题面/答案键，保持分母 610。

- v3 qid 51（三人赛跑）：原条件不足，两个排列都满足。补「小刚比小丽快」使解唯一；
  判据从「含三人名」改成**必须按顺序出现**（order）。
- v3 qid 76（三角形最大角）：原答案键自相矛盾（既说“正确”又承认等边时等于 60 度）。
  定稿为「不正确」，理由是等边三角形反例。
"""
from __future__ import annotations

import json
import pathlib
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

p = pathlib.Path(__file__).resolve().parents[2] / "docs/bench/bench300-v3-1123.json"
d = json.loads(p.read_text(encoding="utf-8"))
n = 0
for it in d:
    if int(it["id"]) == 51:
        it["q"] = ("小红、小刚、小丽三人参加跑步比赛。已知：小红不是第一名，小刚不是最后一名，"
                   "小丽比小红快，小刚比小丽快。请排出第一到第三名。")
        it["want"] = ("小刚第一，小丽第二，小红第三。因为小刚比小丽快、小丽比小红快，"
                      "所以顺序是小刚最快、小丽其次、小红最后。")
        it["check"] = {"order": [["小刚"], ["小丽"], ["小红"]]}
        it["key_fix_1123b"] = "补条件「小刚比小丽快」使解唯一；判据改为必须按顺序出现（order）"
        n += 1
    elif int(it["id"]) == 76:
        it["want"] = ("不正确。反例是等边三角形：三个内角都是 60 度，最大角等于 60 度，并不大于 60 度。"
                      "所以这句话是错的。")
        it["check"] = {"all": [["不正确", "错", "不成立", "是错的", "错误"],
                               ["等边", "正三角形"],
                               ["60", "六十"]]}
        it["key_fix_1123b"] = "原键自相矛盾（写「正确」又承认等边时等于 60 度）；定稿为「不正确」"
        n += 1
p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"✅ 修了 {n} 道题 → {p}")
for it in d:
    if int(it["id"]) in (51, 76):
        print(f"  id{it['id']}: {it['want'][:40]}… check={it['check']}")
