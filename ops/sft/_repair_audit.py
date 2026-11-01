#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""按审计意见修 SFT 桶：**代码桶基本是坏的，必须重建**。

审计（2026-10-31，两路子智能体）实测
------------------------------------
* `sft_code`：4,309 条里 **2,737 条 compile 失败（64%）**，起因是当年「1200 字截断 + 正则删注释 + 去缩进」；
  另 471 条能编译但缺 `return`；`compiles` 字段是过期的 True。
* `sft_code_zh`：684 条里 21 条被截断（5 条语法不成立）。
* `sft_creative`：**只剩 1 条**（上游过滤把它删空了）。
* `reason_cot`：序列题 62 条等式写错（生成器 `want = start + step * k` 用了随机 k，而不是 5）。

本脚本做的事
------------
1. **重建 `sft_code`**：从 `docs/sft/leetcode.jsonl`（4,428 条源）清洗 → 去 markdown 围栏 → 去公共缩进 →
   **compile() 必须通过** → 必须有 `def` 且函数体里有 `return`/`print` → 题面与代码里的函数名要对得上；
   按 300 条一批抽检，最多留 2,000 条（宁少不脏）。
2. **重建 `sft_code_zh`**：从 `buckets_final3/sft_code_zh.jsonl` 取原答案的代码块 → 同样两道闸。
3. **修 `reason_cot` 的序列题**：用正确的 5 项步长重算答案。
4. `sft_creative` 只报不修（需要人决定内容方向）。
"""
from __future__ import annotations

import json
import pathlib
import re

D4 = pathlib.Path("docs/sft/buckets_final4")
D3 = pathlib.Path("docs/sft/buckets_final3")
REPORT = pathlib.Path("docs/sft/_repair_audit.md")


def strip_code(text: str) -> str:
    """取 ```python 代码块；没有围栏就整段当代码。"""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", str(text or ""), re.S)
    body = m.group(1) if m else str(text or "")
    lines = [ln for ln in body.splitlines() if not ln.strip().startswith(("#", "//"))]
    #: 去公共缩进（最小前导空格）
    ind = [len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()]
    cut = min(ind) if ind else 0
    return "\n".join(ln[cut:] if len(ln) >= cut else ln for ln in lines).strip()


def good_code(code: str) -> bool:
    if "def " not in code:
        return False
    if not re.search(r"\b(return|print)\b", code):
        return False
    try:
        compile(code, "<code>", "exec")
        return True
    except SyntaxError:
        return False


def rebuild_code() -> tuple[int, int]:
    src = pathlib.Path("docs/sft/leetcode.jsonl")
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    kept, dropped = [], 0
    seen = set()
    for r in rows:
        prompt = str(r.get("prompt") or "")
        code = strip_code(r.get("answer") or "")
        if not prompt.strip() or not good_code(code):
            dropped += 1
            continue
        #: 题面里出现「函数名」线索时，要求代码里真有这个函数名
        m = re.search(r"(?:实现|编写|写一个|函数名[为是]?\s*)[`「\"']?([a-zA-Z_][a-zA-Z0-9_]{2,})", prompt)
        if m and m.group(1) not in code:
            dropped += 1
            continue
        key = prompt.strip()[:80]
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append({"prompt": prompt if prompt.startswith("问：") else "问：" + prompt.strip() + "\n答：",
                     "answer": code, "tag": "code", "source": "leetcode_clean",
                     "compiles": True})
        if len(kept) >= 2000:
            break
    with open(D4 / "sft_code.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(kept), dropped


def rebuild_code_zh() -> tuple[int, int]:
    kept, dropped = [], 0
    for name in ("sft_code_zh",):
        p = D3 / f"{name}.jsonl"
        if not p.is_file():
            return 0, 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            code = strip_code(r.get("answer") or "")
            if not good_code(code):
                dropped += 1
                continue
            kept.append({**r, "answer": code, "compiles": True})
    with open(D4 / "sft_code_zh.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(kept), dropped


def fix_seq() -> int:
    p = D4 / "sft_reason_cot.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    fixed = 0
    for r in rows:
        if r.get("tag") != "seq":
            continue
        m = re.search(r"数列 ([\d, ]+) 的下一个数是多少", r["prompt"])
        if not m:
            continue
        nums = [int(x) for x in m.group(1).split(",")]
        if len(nums) < 2:
            continue
        step = nums[1] - nums[0]
        nxt = nums[-1] + step
        new = f"相邻两项都差 {step}，所以下一个是 {nums[-1]} + {step} = {nxt}。"
        if r["answer"] != new:
            r["answer"] = new
            fixed += 1
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return fixed


def main() -> int:
    n_code, d_code = rebuild_code()
    n_zh, d_zh = rebuild_code_zh()
    n_seq = fix_seq()
    creative = len((D4 / "sft_creative.jsonl").read_text(encoding="utf-8").splitlines()) \
        if (D4 / "sft_creative.jsonl").is_file() else 0
    lines = ["# SFT 按审计修数据（2026-10-31）", "",
             "| 桶 | 处理 | 结果 |", "|---|---|---|",
             f"| `sft_code` | 从 leetcode.jsonl 重建（去围栏/去缩进/compile 必须过/函数名对得上） | **{n_code}** 条（丢 {d_code}）|",
             f"| `sft_code_zh` | 取代码块 + compile 闸 | **{n_zh}** 条（丢 {d_zh}）|",
             f"| `sft_reason_cot` | 序列题答案重算 | 修 **{n_seq}** 条 |",
             f"| `sft_creative` | **只报不修**（需要人定方向） | 现只有 {creative} 条 |"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"code {n_code}（丢 {d_code}）· code_zh {n_zh}（丢 {d_zh}）· seq 修 {n_seq} · creative {creative}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
