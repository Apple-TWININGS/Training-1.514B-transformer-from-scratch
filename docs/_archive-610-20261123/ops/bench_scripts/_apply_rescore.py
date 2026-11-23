# -*- coding: utf-8 -*-
"""把修题后的离线重判（`dist/20261123/rescore_1123b.json`）写回 board610.json，并下掉裁判本人那行。

- 更新 total / rate / v3 / tool / kn / dims
- 删除 `deepseek-flash` 行：它是严判裁判本人（DeepSeek-V4.1-Flash），留着会自评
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
BOARD = ROOT / "docs/bench/board610.json"
RESC = ROOT / "dist/20261123/rescore_1123b.json"

MAP = {
    "Kimi-K3": "kimi-k3", "Claude-Opus-5.5": "claude-opus-5-5",
    "DeepSeek-v4-pro": "deepseek-v4-pro", "GLM-5.3": "glm-5.3",
    "GPT-6-Astra": "gpt-6-astra", "Gemini-3.8-Flash": "gemini-3.8-flash",
    "Grok-4.7": "grok-4.7", "Qwen3.6-35B-A3B": "qwen3.6-35b-a3b",
    "Qwen3-1.7B": "qwen3-1.7b", "Qwen2.5-1.5B-Instruct": "qwen25-1.5b-inst",
    "Qwen2.5-0.5B-Instruct": "qwen25-0.5b-inst", "Qwen3.5-0.8B-Instruct": "qwen35-0.8b-instruct",
    "Qwen3-0.6B": "qwen3-0.6b", "Qwen3.5-0.8B-Base": "qwen35-0.8b-base",
    "MiniCPM4-0.5B": "minicpm4-0.5b", "R1-Distill-7B": "r1-distill-7b",
    "R1-Distill-1.5B": "r1-distill-1.5b", "Llama-3.2-1B": "llama-3.2-1b-instruct",
    "Hunyuan-0.5B": "hunyuan-0.5b", "Gemma-3-270M": "gemma-3-270m-it",
    "SmolLM2-360M": "smollm2-360m-instruct", "OLMo-1B": "olmo-1b",
    "v8.15": "v815", "v8.14": "v814", "v4": "sft_v4", "V9": "v9", "v8.10": "v810",
    "v6d": "v6d", "v7b": "v7b", "v6d_50": "v6d_50", "v8.13": "v813", "v8.12": "v812",
    "v4plus": "v4plus", "v8.3+补课": "v83patch", "v8.3": "v83", "v6": "v6", "v6b": "v6b",
    "v8.4(60%)": "v84_60p", "v8.8(60%)": "v88_60p", "v8.9": "v89",
    "ms6": "armB_S16_B200k_ms6", "ms5": "armB_S16_B200k_ms5", "ms": "armB_S16_B200k_ms",
    "ms7": "armB_S16_B200k_ms7", "gen": "armB_gen", "pro": "armB_pro",
    "B500pro": "armB_S12_B500pro",
}
DROP = {"deepseek-flash"}


def main() -> int:
    board = json.loads(BOARD.read_text(encoding="utf-8"))
    resc = json.loads(RESC.read_text(encoding="utf-8"))
    kept, hit, miss, dropped = [], 0, [], []
    for r in board["rows"]:
        if r["model"] in DROP:
            dropped.append(r["model"])
            continue
        key = MAP.get(r["model"])
        v = resc.get(key) if key else None
        if v:
            r["total"] = v["total"]
            r["n"] = v["n"]
            r["rate"] = round(v["total"] / max(1, v["n"]) * 100, 1)
            r["v3"] = v["by_suite"].get("v3", 0)
            r["tool"] = v["by_suite"].get("tool", 0)
            r["kn"] = v["by_suite"].get("supp", 0)
            r["dims"] = {k: [v["dims"].get(k, 0), (r.get("dims") or {}).get(k, [0, 0])[1]]
                         for k in (r.get("dims") or {})}
            r["judge"] = "v5.6+patch+key1123b"
            hit += 1
        else:
            miss.append(r["model"])
        kept.append(r)
    board["rows"] = kept
    BOARD.write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"✅ 更新 {hit} 行；下掉 {dropped}；剩余 {len(kept)} 行")
    if miss:
        print("   未重判（保留旧分）：", "、".join(miss))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
