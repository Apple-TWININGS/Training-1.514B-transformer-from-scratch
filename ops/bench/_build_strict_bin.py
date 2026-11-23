# -*- coding: utf-8 -*-
"""「严判」列改用**已有的 0/1 判定记录**（不再新花钱重判）。

两个来源：
  1. `docs/bench/_rejudge_api.json` —— 10 个商业/外部模型的二值严判（含逐维），
     答案键 1123，一次一题的读答案方式。
  2. 我方臂：`docs/交接-20261122-晚班.md` 记的人工核验数 + `dist/20261122/review/strict_vs_regex_v810.tsv`
     的逐题存档（v8.10 = 118/610）。

没被这两个来源覆盖的臂/模型一律留空（`—`），**绝不拿 regex 或 0.5 分口径顶上**。
产物：`docs/bench/strict_bin1123.json`
"""
from __future__ import annotations

import json
import pathlib
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = pathlib.Path(__file__).resolve().parents[2]
API = ROOT / "docs/bench/_rejudge_api.json"
OUT = ROOT / "docs/bench/strict_bin1123.json"

#: 我方臂：0/1 人工核验（旧 610 卷，键为 1123 之前的版本；分母 610）
OURS = {
    "v8.10": (118, "strict_vs_regex_v810.tsv 逐题存档（630 条里 118 条通过）"),
    "v8.3": (153, "交接-20261122-晚班.md：187 → 人工核验 153"),
    "v4": (155, "交接-20261122-晚班.md：209 → 人工核验 155"),
    "v6d": (143, "交接-20261122-晚班.md：198 → 人工核验 143"),
    "v7b": (156, "交接-20261122-晚班.md：197 → 人工核验 156"),
}

NAME = {
    "kimi-k3": "Kimi-K3", "claude-opus-5-5": "Claude-Opus-5.5",
    "deepseek-v4-pro": "DeepSeek-v4-pro", "glm-5.3": "GLM-5.3",
    "gpt-6-astra": "GPT-6-Astra", "gemini-3.8-flash": "Gemini-3.8-Flash",
    "grok-4.7": "Grok-4.7", "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B",
    "MiniCPM-1B-sft": "MiniCPM-1B-sft", "claude-fable-5-2": "Claude-Fable-5.2",
}


def main() -> int:
    rows = {}
    api = json.loads(API.read_text(encoding="utf-8"))
    for k, v in api.items():
        name = NAME.get(k, k)
        n = int(v.get("n") or 610)
        ok = float(v.get("total") or 0)
        rows[name] = {"ok": ok, "n": n, "rate": round(ok / n * 100, 1),
                      "src": "_rejudge_api.json（0/1 逐题，键 1123）"}
    for name, (ok, src) in OURS.items():
        rows[name] = {"ok": ok, "n": 610, "rate": round(ok / 610 * 100, 1), "src": src}
    meta = {
        "title": "610 · 严判（只给 0/1，不再有 0.5）",
        "protocol": "每条答案判定『完全正确 = 1 / 其余 = 0』；部分正确按 0 计。",
        "sources": "docs/bench/_rejudge_api.json（外部模型）+ 人工核验逐题记录（我方臂）",
        "why": "0.5 那套会把我方抬高 10–16 题；用户决定只用 0/1 口径，且不再新花钱重判。",
        "blank": "未覆盖的行留空，不用 regex 或连续分冒充。",
        "rows": len(rows),
    }
    OUT.write_text(json.dumps({"meta": meta, "scores": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"✅ {OUT} · {len(rows)} 行（0/1 口径）")
    for name, v in sorted(rows.items(), key=lambda kv: -kv[1]["rate"]):
        print(f"  {name:<22}{v['ok']:>6.0f}/{v['n']}  {v['rate']:>5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
