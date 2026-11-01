#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""修 `sft_notes*` 里「题面不完整」的那些（用户 2026-10-31 指出）。

三类真问题
----------
1. **括号没闭合**：`6.2.2 Cosmos：统一 Vision-Language-Action`（原文有 `（VLA）` 被截掉）；
2. **题面是代码行**：`plt.axhline(y=true_var, color='r', ...)`；
3. **以连接词结尾**（的 / 和 / 与 / 在 / 为 / 是 / 及）—— 明显被切断。

修法（按优先级）
----------------
a. 答案里第一条加粗标题 `**…**` → 用它；
b. 否则取答案第一句（到 `。！？；` 或 30 字）；
c. 都不行 → 删掉这条。

产物：就地覆盖 + 报告。
"""
from __future__ import annotations

import json
import pathlib
import re

D = pathlib.Path("docs/sft/buckets_final4")
REPORT = pathlib.Path("docs/sft/_notes_title_fix2.md")

TITLE = re.compile(r"讲讲\s*[「\[]([^」\]]*)[」\]]")
BOLD = re.compile(r"\*\*\s*(?:[0-9]+[.、)]\s*)?([^*]{2,40}?)\s*\*\*")
CODEHINT = re.compile(r"(=|plt\.|def |import |\{|\}|\bx\b\|)|^\s*[a-z_]+\(.*\)\s*$")
CONNECT = re.compile(r"(的|和|与|在|为|是|及|以及|或|对|把|被)$")


def unbalanced(t: str) -> bool:
    for a, b in (("(", ")"), ("（", "）"), ("[", "]"), ("【", "】")):
        if t.count(a) != t.count(b):
            return True
    return False


def from_answer(a: str) -> str:
    b = BOLD.search(a)
    if b:
        cand = b.group(1).strip()
        if 3 <= len(cand) <= 40:
            return cand
    first = re.split(r"[。！？；\n]", " ".join(str(a).split()))[0]
    first = first.strip(" #*-—")
    return first[:30] if len(first) >= 4 else ""


def main() -> int:
    stats = []
    for name in ("sft_notes", "sft_notes_html", "sft_notes_bili"):
        p = D / f"{name}.jsonl"
        if not p.is_file():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        kept, fixed, dropped = [], 0, 0
        for r in rows:
            q = str(r.get("prompt") or "")
            m = TITLE.search(q)
            if not m:
                kept.append(r)
                continue
            t = m.group(1).strip()
            bad = (unbalanced(t) or CODEHINT.search(t) or CONNECT.search(t)
                   or len(t) < 3)
            if not bad:
                kept.append(r)
                continue
            cand = from_answer(str(r.get("answer") or ""))
            if cand and not unbalanced(cand) and not CODEHINT.search(cand):
                r["prompt"] = q.replace(m.group(0), f"讲讲「{cand}」")
                fixed += 1
                kept.append(r)
            else:
                dropped += 1
        with open(p, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats.append((name, len(rows), len(kept), fixed, dropped))
        print(f"  {name:<18}{len(rows):>6,} → {len(kept):>6,}（换题面 {fixed}，删 {dropped}）")

    lines = ["# notes 题面不完整修复（第二轮，2026-10-31）", "",
             "用户指出：「题面不全，在 notes 里面」。", "",
             "| 桶 | 原条数 | 现条数 | 换题面 | 删 |", "|---|---|---|---|---|"]
    for name, n0, n1, fx, dr in stats:
        lines.append(f"| `{name}` | {n0:,} | {n1:,} | {fx} | {dr} |")
    lines += ["", "## 判据", "",
              "括号未闭合 / 题面像代码（`=`、`plt.`、`def `）/ 以连接词（的、和、与、在、为、是、及）结尾 → "
              "从答案里取第一条加粗标题或首句替换；取不到就删。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
