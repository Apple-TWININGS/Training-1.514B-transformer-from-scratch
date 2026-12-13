# -*- coding: utf-8 -*-
"""把 610 题面改造为“结构化长答”版（610-long v1，2026-12-13）

规则：
- 只改 knowledge / domain / reasoning / english / translation / creative 六维
- 题面去掉“简短/只写/一句话”等措辞，追加结构化要求（结论先行 + 分点依据 + 明确不确定处）
- 判据：保留内容键（all/any/num...），删除 len_max，加 len_min（知识/领域 200 字，其余 150 字）
- max_tok 提高到 512
- tool / code / fmt 维保持原样（JSON/代码/格式题本来就该短）

用法：python ops/bench/_make_610_long.py
输出：docs/bench/610-long-v1/{bench300-v3-long.json, tool_125.json, supp_200-long.json, MAPPING.md}
"""
from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = [
    (ROOT / "docs/bench/bench300-v3-1123.json", "bench300-v3-long.json"),
    (ROOT / "dist/20261122/bench/tool_125.json", "tool_125.json"),
    (ROOT / "dist/20261122/bench/supp_200.json", "supp_200-long.json"),
]
OUT = ROOT / "docs/bench/610-long-v1"
LONG_DIMS = {"knowledge", "domain", "reasoning", "english", "translation", "creative"}
LEN_MIN = {"knowledge": 200, "domain": 200, "reasoning": 150, "english": 120,
           "translation": 100, "creative": 150}
INSTR = ("\n\n请先给结论，再分点说明依据（2–5 点）；涉及数字/法条/专有名词时说清来源口径；"
         "不确定的部分请明确说明，不要编造。全文 200–500 字，不要只写一句话。")
STRIP = re.compile(r"(只写|只输出|一句话|简短|简洁回答|直接给答案|不用解释|越短越好)[，,。；;\s]*")


def transform(item: dict) -> dict:
    dim = str(item.get("dim") or "")
    new = json.loads(json.dumps(item, ensure_ascii=False))
    if dim not in LONG_DIMS:
        return new
    q = STRIP.sub("", str(new.get("q") or "")).strip()
    if "请先给结论" not in q:
        q = q + INSTR
    new["q"] = q
    ck = dict(new.get("check") or {})
    ck.pop("len_max", None)
    ck["len_min"] = LEN_MIN.get(dim, 150)
    new["check"] = ck
    new["max_tok"] = 512
    new["long_v1"] = True
    return new


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = []
    for src, name in SRC:
        data = json.loads(src.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else data.get("items", [])
        new_items = [transform(x) for x in items]
        changed = sum(1 for a, b in zip(items, new_items) if b.get("long_v1"))
        (OUT / name).write_text(json.dumps(new_items, ensure_ascii=False, indent=1), encoding="utf-8")
        stats.append((name, len(items), changed))
    lines = ["# 610-long v1（2026-12-13）", "",
             "把 knowledge/domain/reasoning/english/translation/creative 六维从“短答”改为“结构化长答”：",
             "- 删除 len_max，新增 len_min（知识/领域 200 字）",
             "- max_tok 128 → 512",
             "- 题面追加：结论先行 + 分点依据 + 不确定要说明", "",
             "| 文件 | 题数 | 改造数 |", "|---|---:|---:|"]
    for name, n, c in stats:
        lines.append(f"| {name} | {n} | {c} |")
    (OUT / "MAPPING.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
