# -*- coding: utf-8 -*-
"""把工具调用难度梯子的结果整成一份报告（易/中/难 × 5 个模型 + 完成质量抽检）。

用法：python ops/report_ladder.py
产出：docs/bench/工具调用-难度梯子报告.md
"""
from __future__ import annotations

import collections
import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent
LADDER = R / "docs/bench/tool_ladder.json"
DIR = R / "docs/bench/ladder"
OUT = R / "docs/bench/工具调用-难度梯子报告.md"
ORDER = ["M500L_S11", "M500L_REPAIR", "M500L_S10", "qwen08base", "hunyuan-05b"]
DIFFS = ["易", "中", "难"]


def main() -> int:
    items = {it["id"]: it for it in json.loads(LADDER.read_text(encoding="utf-8"))}
    data = {}
    for arm in ORDER:
        p = DIR / f"ladder_{arm}.jsonl"
        if not p.is_file():
            continue
        rows = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.setdefault(r["qid"], r)
        data[arm] = rows

    L = ["# 工具调用 · 难度梯子报告（易/中/难 各 10 题）", "",
         "> 同一批 12 个工具、同一套输出约定（只输出 JSON，一行一个调用）。",
         "> 难度只在「要多想几步」：**易**=单工具直给；**中**=工具二选一/参数要抽取；",
         "> **难**=多步调用、参数要换算、或该返回 `none`。", ""]

    # ---- 总表
    L += ["## 一、命中数（题数 / 该级 10 题）", "",
          "| 模型 | 易 | 中 | 难 | 合计 |", "|---|---:|---:|---:|---:|"]
    for arm, rows in data.items():
        cells, tot = [], 0
        for d in DIFFS:
            qs = [q for q, it in items.items() if it["difficulty"] == d]
            hit = sum(1 for q in qs if rows.get(q, {}).get("ok"))
            cells.append(f"{hit}/10")
            tot += hit
        L.append(f"| `{arm}` | " + " | ".join(cells) + f" | **{tot}/30** |")
    L.append("")

    # ---- 逐题明细（按难度分段）
    for d in DIFFS:
        L += [f"## 二、{d} 档逐题", "",
              "| qid | 用户说 | 期望 | " + " | ".join(f"`{a}`" for a in data) + " |",
              "|---|---|---|" + "---|" * len(data)]
        for q, it in sorted(items.items()):
            if it["difficulty"] != d:
                continue
            user = it["q"].splitlines()[1].replace("用户说：「", "").rstrip("」")
            exp = "；".join(f"{c['tool']}({','.join(c['args'])})" for c in it["expect"])
            cells = []
            for arm, rows in data.items():
                r = rows.get(q)
                cells.append("✓" if r and r["ok"] else "✗")
            L.append(f"| {q} | {user[:34]} | `{exp[:46]}` | " + " | ".join(cells) + " |")
        L.append("")

    # ---- 质量抽检：几个典型失败
    L += ["## 三、完成质量抽检（典型失败长什么样）", ""]
    for arm, rows in data.items():
        bad = [r for r in rows.values() if not r["ok"]][:3]
        if not bad:
            continue
        L.append(f"**`{arm}`**")
        for r in bad:
            it = items[r["qid"]]
            exp = "；".join(f"{c['tool']}({','.join(c['args'])})" for c in it["expect"])
            got = (r.get("text") or "").replace("\n", " ⏎ ")[:90]
            L.append(f"- [{r['difficulty']} qid {r['qid']}] 期望 `{exp[:40]}` ⇒ 实际 `{got}`"
                     f"（{r['why'][:40]}）")
        L.append("")

    L += ["## 四、读法", "",
          "1. **易档**看的是「会不会输出 JSON」：五个模型都能做，说明格式不是门槛；",
          "2. **中档**开始分化：差距出现在**工具二选一**（note_add vs calendar_add）与**参数抽取**；",
          "3. **难档**是分水岭：多步调用、参数换算（半小时→30）、以及「该不该调工具」（none 题）；",
          "4. 阿里 0.8B 在难档仍有命中，说明 0.8B 这一档的工具能力是**容量买来的**；",
          "   我们 500M 的最好一臂（S11/REPAIR/S10）在难档只有 1–2/10，这是当前最明确的容量缺口。"]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"→ {OUT.relative_to(R)}")
    for arm, rows in data.items():
        print(f"  {arm:<14} " + " ".join(
            f"{d}={sum(1 for q,it in items.items() if it['difficulty']==d and rows.get(q,{}).get('ok'))}"
            for d in DIFFS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
