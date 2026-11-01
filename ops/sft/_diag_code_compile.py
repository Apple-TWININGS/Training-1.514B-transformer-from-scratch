#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断 sft_code 里「看起来是合法 Python 却编译失败」的原因。"""
from __future__ import annotations

import json
import pathlib

P = pathlib.Path("docs/sft/buckets_final2/sft_code.jsonl")
FENCE = "`" * 3


def main() -> int:
    rows = [json.loads(l) for l in P.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = [r for r in rows if not r.get("compiles")]
    print(f"总 {len(rows)} · 语法错 {len(bad)}")
    r = bad[0]
    code = r["answer"]
    print("末尾:", repr(code[-100:]))
    print("含围栏:", FENCE in code)
    try:
        compile(code, "<a>", "exec")
        print("居然能编译")
    except SyntaxError as e:
        print(f"SyntaxError: {e.msg} | line {e.lineno} | {(e.text or '').rstrip()[:80]}")
    # 统计失败原因分布
    from collections import Counter
    c = Counter()
    for r in bad:
        try:
            compile(r["answer"], "<a>", "exec")
        except SyntaxError as e:
            c[e.msg] += 1
    print("\n失败原因 top8:")
    for k, v in c.most_common(8):
        print(f"  {v:>5}  {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
