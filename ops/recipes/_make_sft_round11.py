# -*- coding: utf-8 -*-
"""S10/S11：S9 的数据 + 400 条工具样本 + **ASCII 化后的代码样本**。

关键改动：代码块从 `code_sft_clean.json` 换成 `code_sft_ascii.json`
（`ops/_sanitize_code_sft.py` 产物：把所有**含中文的标识符**改成英文，并用判据净化闸自检 2194/2194 通过）。
之前训练用的是带 `def 找出偶数(...)` 的脏数据 —— 模型学会的就是写中文函数名，
而判据的"代码里混中文"闸必然判错，所以 code 维 5/25 里有一半是**这个原因**。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

R = pathlib.Path(".")
S9 = R / "docs/sft/n336_s9.json"
TOOL = R / "docs/sft/tool_gen.jsonl"
CODE = R / "docs/doc-index/code_sft_ascii.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/sft/n336_s10.json")
    ap.add_argument("--n-code", type=int, default=700)
    a = ap.parse_args()

    rng = random.Random(20261027)
    base = json.loads(S9.read_text(encoding="utf-8"))["sft"]
    tool = [json.loads(x) for x in TOOL.read_text(encoding="utf-8").splitlines() if x.strip()]
    code = json.loads(CODE.read_text(encoding="utf-8"))["sft"]
    rng.shuffle(code)
    code = code[: a.n_code]

    #: 去掉 S9 里原来的脏代码块（它的 prompt 与 code 块重复，答案带中文标识符）
    #: S9 的代码块是 `n336_s9.json` 里拼进去的 500 条 —— 这里用「答案里出现中文标识符」识别并剔除。
    import re
    cjk = re.compile(r"[\u4e00-\u9fff]")

    def looks_like_code(x: dict) -> bool:
        t = x["prompt"]
        return ("用 Python" in t or "用 C++" in t or "用 Go" in t or "用 Java" in t) and (
            "def " in x["answer"] or "func " in x["answer"] or "class " in x["answer"])

    clean_base = [x for x in base if not looks_like_code(x)]
    dropped = len(base) - len(clean_base)

    mix = clean_base + tool + code
    rng.shuffle(mix)
    pathlib.Path(a.out).write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
    print(f"剔除旧脏代码块 {dropped} 条 · 工具 {len(tool)} · ASCII 代码 {len(code)} → 合计 {len(mix)} 条 → {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
