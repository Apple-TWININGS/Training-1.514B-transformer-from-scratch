# -*- coding: utf-8 -*-
"""检查题目里**泄漏答案**（题面直接把期望输出写出来了）。

用户发现 `#295` 那种：
    题面：「…这句不需要任何工具。只输出一行 JSON：{"tool": "none", "args": {}}」
    期望：{"tool": "none", "args": {}}
⇒ 一字不差，等于送分。

检测规则（只报可疑，不自动改题）：
    1. `check.json` 的题：把期望的 tool 名 / args 值拼成若干形态，若**原样出现在题面** ⇒ 泄漏；
    2. 题面里出现 `"tool": "<真实工具名>"`（而不是占位符 函数名/<name>）⇒ 可疑；
    3. 题面里出现 `"none"` 且期望 tool 就是 none ⇒ 泄漏。

用法：python ops/check_prompt_leak.py [--bench200] [--final] [--write]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

R = pathlib.Path(__file__).resolve().parent.parent
PLACEHOLDERS = {"函数名", "<name>", "<function-name>", "name", "tool_name", "?"}


def suspects(it: dict) -> list[str]:
    q = it.get("q") or ""
    ck = it.get("check") or {}
    hits = []
    js = ck.get("json")
    if isinstance(js, dict):
        tool = str(js.get("tool") or "")
        args = js.get("args") or {}
        if tool and tool.lower() not in PLACEHOLDERS:
            if f'"tool": "{tool}"' in q or f'"tool":"{tool}"' in q:
                hits.append(f'题面出现期望的 "tool": "{tool}"')
        for k, vals in args.items():
            for v in (vals if isinstance(vals, list) else [vals]):
                v = str(v)
                if len(v) >= 2 and f'"{k}": "{v}"' in q.replace(" ", ""):
                    hits.append(f'题面出现期望参数 "{k}": "{v}"')
                    break
    #: 通用：题面里出现已填好的工具名（非占位符）
    for m in re.finditer(r'"tool"\s*:\s*"([^"]+)"', q):
        val = m.group(1)
        if val not in PLACEHOLDERS:
            hits.append(f'题面直接给出 "tool": "{val}"')
    return sorted(set(hits))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows = []
    for name, label in (("bench200.json", "期中"), ("bench_final.json", "期末")):
        items = json.loads((R / "docs/bench" / name).read_text(encoding="utf-8"))
        for it in items:
            h = suspects(it)
            if h:
                rows.append({"卷": label, "qid": it["id"], "dim": it["dim"],
                             "问题": it["q"][:80], "泄漏": h})
    print(f"共 {len(rows)} 题可疑：")
    for r in rows:
        print(f"  [{r['卷']} qid {r['qid']} · {r['dim']}] {r['问题']}")
        for h in r["泄漏"]:
            print(f"      ↳ {h}")
    if a.write:
        out = R / "docs" / "bench" / "题面泄漏检查.md"
        L = ["# 题面泄漏检查（题面把期望输出写出来了）", "",
             f"> 自动扫描 `bench200.json` / `bench_final.json`，命中 **{len(rows)}** 题。",
             "> 这类题等于送分，会让工具调用/格式维度的分数虚高。", "",
             "| 卷 | qid | 维度 | 题面 | 泄漏内容 |", "|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['卷']} | {r['qid']} | `{r['dim']}` | {r['问题']} | "
                     + "<br>".join(r["泄漏"]) + " |")
        out.write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"\n→ {out.relative_to(R)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
