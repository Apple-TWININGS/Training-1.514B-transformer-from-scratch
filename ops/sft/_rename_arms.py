# -*- coding: utf-8 -*-
"""SFT 臂改名：旧运行 ID → 数据包名（2026-11-26 用户要求）。

d1→d2c_w  d2→d2c  d3→d3c_w  d4→d3c  d5→d4c_w  d6→d4c  d7→d5c_w  d8→d5c
同时重命名 ckpt / 610 原始答卷 / letter30 / en150 / chat37 / done 标记。
幂等：旧文件不存在则跳过。
"""
from __future__ import annotations

import pathlib

MAP = {"d1": "d2c_w", "d2": "d2c", "d3": "d3c_w", "d4": "d3c",
       "d5": "d4c_w", "d6": "d4c", "d7": "d5c_w", "d8": "d5c"}
CKPT = pathlib.Path("/root/autodl-tmp/ckpt_100p")
EVAL = pathlib.Path("/root/autodl-tmp/eval")
ROOT = pathlib.Path("/root")


def mv(src: pathlib.Path, dst: pathlib.Path):
    if src.exists() and not dst.exists():
        src.rename(dst)
        print(f"  {src.name} → {dst.name}")


for old, new in MAP.items():
    print(f"== {old} → {new}")
    mv(CKPT / f"sft_{old}.pt", CKPT / f"sft_{new}.pt")
    mv(EVAL / "board" / f"sft_{old}_610.jsonl", EVAL / "board" / f"sft_{new}_610.jsonl")
    mv(EVAL / "board" / f"sft_{old}_610_score.json", EVAL / "board" / f"sft_{new}_610_score.json")
    for kind in ("letter30", "en150", "chat37"):
        mv(EVAL / f"{kind}_{old}.json", EVAL / f"{kind}_{new}.json")
    mv(ROOT / f"_sft_{old}.done", ROOT / f"_sft_{new}.done")
    for pat in (f"_eval_{old}_610.log", f"_eval_{old}_letter.log", f"_eval_{old}_en.log",
                f"_eval_{old}_chat.log", f"_sft_{old}.log"):
        mv(ROOT / pat, ROOT / pat.replace(f"_{old}", f"_{new}"))
print("改名完成")
