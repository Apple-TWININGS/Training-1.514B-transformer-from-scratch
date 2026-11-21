# -*- coding: utf-8 -*-
"""610 错题形状分析（2026-11-21）：所有版本的答卷集中比对"""
from __future__ import annotations

import collections
import json
import pathlib
import re

POOL = pathlib.Path(r"D:\from-laptop\_evalpool")
EXTRA = [pathlib.Path(r"D:\from-laptop") / f for f in
         ("_v7b_610_v3.jsonl", "_v7b_610_tool.jsonl", "_v7b_610_supp.jsonl")]


def shape(r: dict) -> str:
    t = str(r.get("text") or "").strip()
    if not t:
        return "空白"
    if len(t) < 6:
        return "过短"
    cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
    latin = len(re.findall(r"[A-Za-z]{3,}", t))
    if latin > 6 and cjk < 10:
        return "英文乱入"
    flat = re.sub(r"\s+", "", t)
    if len(flat) >= 24:
        grams = [flat[i:i + 6] for i in range(0, len(flat) - 6, 2)]
        if grams and len(set(grams)) / len(grams) < 0.45:
            return "复读"
    if re.search(r"\d{3,}|第\s*\d+\s*[条章]|共\s*\d+\s*卷", t) and len(t) > 60:
        return "编造细节"
    if len(t) < 20:
        return "过短"
    return "答错/答偏"


def load_model_dir(d: pathlib.Path) -> list[dict]:
    rows = []
    for f in d.glob("*_610_*.jsonl"):
        rows += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def main() -> None:
    models: dict[str, list[dict]] = {}
    for d in POOL.iterdir():
        if not d.is_dir():
            continue
        for f in d.glob("*_610_v3.jsonl"):
            name = f.name.replace("_610_v3.jsonl", "")
            rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
            for suf in ("tool", "supp"):
                p = f.parent / f"{name}_610_{suf}.jsonl"
                if p.exists():
                    rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            models.setdefault(name, []).extend(rows)
    if all(p.exists() for p in EXTRA):
        models["v7b(75%)"] = [json.loads(l) for p in EXTRA
                              for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    print(f"模型数 {len(models)}")
    for name, rows in sorted(models.items(), key=lambda kv: -len(kv[1]))[:8]:
        bad = [r for r in rows if not r.get("ok")]
        cnt = collections.Counter(shape(r) for r in bad)
        top = " · ".join(f"{k} {v*100//max(1,len(bad))}%" for k, v in cnt.most_common(3))
        print(f"{name:<16} 题 {len(rows):>4} · 错 {len(bad):>4} ({len(bad)/max(1,len(rows))*100:4.1f}%) | {top}")


if __name__ == "__main__":
    main()
