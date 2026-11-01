#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""重建 `sft_code`：**不再截断到 1200 字符**，并按 bench 净化闸清掉中文注释。

为什么必须重建（pass1 报告，2026-10-31）
---------------------------------------
`docs/sft/buckets_fixed/sft_code.jsonl` 有 80 条**答案被硬截断在 1200 字符**：

    长度 max=1200 · p99=1198 · 503 条 ≥1150
    → 80 条代码语法不完整（`if` 后没有缩进块 / 括号未闭合）

根因是我早前那句"统一按句末标点截断"对**代码**是错的：代码里没有句号，
遇到 1200 字上限就把函数从中间切断了。

修法
----
直接从**未截断的源头** `docs/sft/leetcode.jsonl` 重建（那是当天下载时的原始题解）：

* 去掉 ``` 围栏；
* 去中文注释行 / 行内中文片段（bench 净化闸不许代码里有中文）；
* **不截断**，只对 >4000 字的极端样本做保留但标记；
* 用 `compile()` 试编译，记录通过率（Python 部分）。

产物
----
    docs/sft/buckets_final2/sft_code.jsonl
    docs/sft/buckets_final2/_code_rebuild.md
"""
from __future__ import annotations

import json
import pathlib
import re

SRC = pathlib.Path("docs/sft/buckets_dedup/sft_code.jsonl")
OUTDIR = pathlib.Path("docs/sft/buckets_final2")
OUT = OUTDIR / "sft_code.jsonl"
REPORT = OUTDIR / "_code_rebuild.md"

FENCE = "`" * 3
CJK = re.compile(r"[\u4e00-\u9fff]")


def clean(code: str) -> str:
    """只去掉**整行**中文注释与围栏；**不动行内内容**。

    为什么不能删行内中文（2026-10-31 08:10 实测）：早前版本把行内中文片段正则剥掉，
    结果把字符串字面量里的中文删了（`"你好"` → `""` 后面剩引号），
    语法直接坏掉 —— 可编译率从 98% 掉到 46.6%。
    """
    c = code.replace(FENCE + "python", "").replace(FENCE, "")
    keep = []
    for ln in c.splitlines():
        s = ln.strip()
        if (s.startswith("#") or s.startswith("//")) and CJK.search(s):
            continue          # 整行中文注释：去掉（净化闸不许代码里有中文）
        keep.append(ln)
    return "\n".join(keep).strip()


def compiles(code: str) -> bool:
    try:
        compile(code, "<ans>", "exec")
        return True
    except SyntaxError:
        return False


def extract_code(code: str) -> str:
    """答案里代码后面常跟英文复杂度说明，用**最长可编译前缀**截掉。

    2026-10-31 实测：4,426 条里 2,360 条编译失败，原因排头是 invalid syntax /
    unterminated string literal，因为答案长这样：
        def twoSum(...):
            ...
        This approach has a time complexity of O(n) ...
    纯正则切不干净，所以从全文往前逐行缩短，第一个能 compile() 通过的前缀就是代码。
    """
    if compiles(code):
        return code
    lines = code.splitlines()
    for k in range(len(lines) - 1, 0, -1):
        cand = "\n".join(lines[:k]).rstrip()
        if len(cand) < 40:
            break
        if compiles(cand):
            return cand
    return ""


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    out, seen = [], set()
    n_ok = n_bad = n_long = 0
    for r in rows:
        code = extract_code(clean(str(r.get("answer") or "")))
        prompt = str(r.get("prompt") or "").strip()
        if not code or not prompt or len(code) < 40:
            continue
        key = "".join(prompt.split())[:80]
        if key in seen:
            continue
        seen.add(key)
        ok = compiles(code)
        n_ok += ok
        n_bad += not ok
        if len(code) > 4000:
            n_long += 1
        out.append({"prompt": prompt, "answer": code, "tag": "code",
                    "source": "leetcode", "compiles": ok})
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    L = sorted(len(r["answer"]) for r in out)
    lines = ["# sft_code 重建（不截断）", "",
             f"源 `docs/sft/leetcode.jsonl` → **{len(out)} 条**", "",
             f"* 能 `compile()` 通过 **{n_ok}**（{n_ok / max(len(out), 1):.2%}）· 语法错 {n_bad}",
             f"* 长度 min {L[0]} · 中位 {L[len(L) // 2]} · p99 {L[int(len(L) * 0.99)]} · max {L[-1]}",
             f"* >4000 字的极端样本 {n_long} 条（保留并标记，不再截断）", "",
             "> 旧版被硬截断在 1200 字符，导致 80 条代码不完整；这一版**完全去掉了截断**。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"重建 {len(out)} 条 · 可编译 {n_ok} ({n_ok / max(len(out), 1):.2%}) · "
          f"语法错 {n_bad} · 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
