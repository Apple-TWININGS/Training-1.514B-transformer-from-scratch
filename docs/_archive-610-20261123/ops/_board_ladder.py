# -*- coding: utf-8 -*-
"""把**工具调用难度梯子**做成正式的榜（取代考卷里那 21 道 agent 题的口径）。

为什么换：考卷的 agent 题只有 21 道、还混着"抄题面就能过"的题（已修，但口径不一）；
梯子有 30 道，**易/中/难各 10 道**，判据是完整 JSON 匹配（工具名 + 每个参数），
能直接看出"多步调用 / 参数换算 / 该不该调"这三层能力。

产出：把 {"ladder": {...}} 并进 `docs/bench/排行榜.json`（页面下拉自动多一项）。
"""
from __future__ import annotations

import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent
TASKS = R / "docs/bench/tool_ladder.json"
DIR = R / "docs/bench/ladder"
BOARD = R / "docs/bench/排行榜.json"
OUT_MD = R / "docs/bench/排行榜-工具梯子.md"
DIFFS = ["易", "中", "难"]
SIZE = {"qwen08base": "0.8B", "hunyuan-05b": "0.5B"}


def size_of(arm: str) -> str:
    if arm in SIZE:
        return SIZE[arm]
    if arm.startswith("M500L"):
        return "500M"
    return "336M"


def main() -> int:
    items = {it["id"]: it for it in json.loads(TASKS.read_text(encoding="utf-8"))}
    rows = []
    for p in sorted(DIR.glob("ladder_*.jsonl")):
        arm = p.stem.replace("ladder_", "")
        recs = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs.setdefault(r["qid"], r)
        dims = {}
        tot = 0
        for d in DIFFS:
            qs = [q for q, it in items.items() if it["difficulty"] == d]
            hit = sum(1 for q in qs if recs.get(q, {}).get("ok"))
            dims[d] = {"ok": hit, "n": len(qs), "pct": round(hit / max(1, len(qs)) * 100, 1)}
            tot += hit
        rows.append({"arm": arm, "size": size_of(arm), "note": f"工具梯子 30 题（易/中/难各 10）",
                     "n": len(items), "strict": round(tot / len(items) * 100, 1),
                     "strict_n": f"{tot}/{len(items)}", "dimeq": round(tot / len(items) * 100, 1),
                     "fmt": None, "fmt_n": "—", "dims": dims, "cover": len(recs)})
    rows.sort(key=lambda r: -r["strict"])

    L = ["# 排行榜 · 工具调用难度梯子（30 题）", "",
         "> 易 / 中 / 难 各 10 题；判据是**完整 JSON 匹配**（工具名 + 每个参数），不是关键词命中。",
         "> 这一栏取代考卷里的 agent 维：考卷 21 题、口径混杂；梯子 30 题、三层可分。", "",
         "| # | 模型 | 规模 | 总分 | 易 | 中 | 难 |", "|---|---|---|---:|---:|---:|---:|"]
    for i, r in enumerate(rows, 1):
        d = r["dims"]
        L.append(f'| {i} | `{r["arm"]}` | {r["size"]} | **{r["strict"]}%** '
                 f'({r["strict_n"]}) | {d["易"]["ok"]}/10 | {d["中"]["ok"]}/10 | {d["难"]["ok"]}/10 |')
    L += ["", "## 读法", "",
          "1. **易档**测「会不会输出受控 JSON」——不会这个，后面免谈；",
          "2. **中档**测「工具二选一 + 参数抽取」——500M 在这一档开始掉；",
          "3. **难档**测「多步调用 / 换算 / 该不该调」——这是**容量**的分水岭（0.8B 仍有 5/10）。"]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")

    board = json.loads(BOARD.read_text(encoding="utf-8")) if BOARD.is_file() else {}
    board["ladder"] = {"title": "工具调用梯子 · 30 题（易/中/难 各 10）", "items": len(items),
                       "dims": DIFFS, "rows": rows}
    BOARD.write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT_MD.relative_to(R)}")
    print(f"✓ 已把 ladder 并进 排行榜.json（现有键：{list(board)}）")
    for i, r in enumerate(rows, 1):
        print(f"  {i}. {r['arm']:<14}{r['strict']:>5}%  易{r['dims']['易']['ok']} 中{r['dims']['中']['ok']} 难{r['dims']['难']['ok']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
