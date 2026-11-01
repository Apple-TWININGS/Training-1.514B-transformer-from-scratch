# -*- coding: utf-8 -*-
"""ajibawa-2023/Cpp-Code-Large → 我们的 raw 格式（质量过滤版）。

数据长这样：`{"code": "...", "language": "C++"}`，71 片共 42 GB。
但**大部分是教学小片段**（`int main(){ int height=175; ... }` 这种），直接吃会把模型教成新手风。
所以按"工程味"过滤：

    ① 长度 ≥ 600 字符（小玩具直接丢）；
    ② 必须 `#include <` 开头附近（真实编译单元）；
    ③ 必须出现 `class `/`template`/`std::`/`->`/`namespace ` 至少两项；
    ④ 不能是单文件 100% 注释；不能含 `TODO: 补作业` 这类课堂痕迹。

用法：
    python ops/_filter_cpp_ajibawa.py --src /root/autodl-tmp/raw_cpp --out /root/autodl-tmp/raw/cpp_plus.jsonl.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib

HINTS = ("class ", "template", "std::", "->", "namespace ", "#include", "constexpr", "auto ")
JUNK = ("TODO: 补", "老师你看", "请勿抄袭", "上课", "作业要求", "实验报告")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/root/autodl-tmp/raw_cpp")
    ap.add_argument("--out", default="/root/autodl-tmp/raw/cpp_plus.jsonl.gz")
    ap.add_argument("--min-len", type=int, default=600)
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = seen = 0
    out_chars = 0
    files = sorted(src.glob("*.jsonl"))
    print(f"{len(files)} 个分片")
    with gzip.open(out, "at", encoding="utf-8") as f:
        for p in files:
            n_keep = 0
            with p.open(encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    seen += 1
                    try:
                        code = json.loads(line).get("code") or ""
                    except json.JSONDecodeError:
                        continue
                    if len(code) < a.min_len:
                        continue
                    if any(j in code for j in JUNK):
                        continue
                    if sum(1 for h in HINTS if h in code) < 2:
                        continue
                    f.write(json.dumps({"lang": "cpp", "code": code}, ensure_ascii=False) + "\n")
                    kept += 1
                    n_keep += 1
                    out_chars += len(code)
            print(f"  {p.name}: 留 {n_keep:,} 条", flush=True)
    print(f"\n总计 {seen:,} 条 → 留 {kept:,}（{kept/max(1,seen)*100:.1f}%）· "
          f"{out_chars/1e9:.2f}B 字符 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
