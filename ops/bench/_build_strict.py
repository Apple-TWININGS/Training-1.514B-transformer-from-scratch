# -*- coding: utf-8 -*-
"""把三份 Flash 严判结果合并成一张「严判分」表：`docs/bench/strict1123.json`

口径（全部相同，写死在 meta 里）：
  · 卷：610 = v3 285 + tool 125 + supp 200，答案键 **bench300-v3-1123.json**
  · 裁判：deepseek-chat（DeepSeek Flash API），temperature 0，batch 10 题一次
  · 每卷：v=1 完全正确 / 0.5 部分正确 / 0 错、答非所问、**含编造事实**
  · 分数 = Σv（满分 610）→ rate = Σv/610
  · 题面截断 q 120 字、参考 160 字、答案 320 字（所有模型同等待遇）

数据来源：
  dist/20261123/ds_judge_api.json     ← 8 个商业 API 模型（fable 答卷为空）
  dist/20261123/ds_judge_multi2.json  ← 7 个外部小模型（键名叫 gpt，实际裁判也是 deepseek-chat）
  dist/20261123/ds_judge_local.json   ← 我方 12 个自训臂
  dist/20261123/ds_judge_hf.json      ← 补齐的其余外部模型（可选）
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
D = ROOT / "dist/20261123"
OUT = ROOT / "docs/bench/strict1123.json"

#: 榜单上的显示名 → 三份结果里的键
ALIAS = {
    "Kimi-K3": ["kimi-k3"],
    "GPT-6-Astra": ["gpt-6-astra"],
    "DeepSeek-v4-pro": ["deepseek-v4-pro"],
    "Claude-Opus-5.5": ["claude-opus-5-5"],
    "GLM-5.3": ["glm-5.3"],
    "Gemini-3.8-Flash": ["gemini-3.8-flash"],
    "Grok-4.7": ["grok-4.7"],
    "Qwen3.6-35B-A3B": ["qwen3.6-35b-a3b"],
    "Claude-Fable-5.2": ["claude-fable-5-2"],
    "Qwen3-1.7B": ["qwen3-1.7b"],
    "Qwen2.5-1.5B-Instruct": ["qwen25-1.5b-inst"],
    "Qwen2.5-0.5B-Instruct": ["qwen25-0.5b-inst"],
    "MiniCPM4-0.5B": ["minicpm4-0.5b"],
    "Llama-3.2-1B": ["llama-3.2-1b-instruct"],
    "Hunyuan-0.5B": ["hunyuan-0.5b"],
    "R1-Distill-1.5B": ["r1-distill-1.5b"],
    "R1-Distill-7B": ["r1-distill-7b"],
    "Qwen3.5-0.8B-Instruct": ["qwen35-0.8b-instruct"],
    "Qwen3-0.6B": ["qwen3-0.6b"],
    "Qwen3.5-0.8B-Base": ["qwen35-0.8b-base"],
    "Gemma-3-270M": ["gemma-3-270m-it"],
    "SmolLM2-360M": ["smollm2-360m-instruct"],
    "OLMo-1B": ["olmo-1b"],
    "v8.15": ["v815"],
    "v8.14": ["v814"],
    "v4": ["sft_v4"],
    "V9": ["v9"],
    "v8.10": ["v810"],
    "v6d": ["v6d"],
    "v7b": ["v7b"],
    "v6d_50": ["v6d_50"],
    "v8.13": ["v813"],
    "v8.12": ["v812"],
    "v4plus": ["v4plus"],
    "v8.3+补课": ["v83patch"],
    "v8.3": ["v83"],
    "v6": ["v6"],
    "v6b": ["v6b"],
    "v8.4(60%)": ["v84_60p"],
    "v8.8(60%)": ["v88_60p"],
    "v8.9": ["v89"],
}


def load(p: pathlib.Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def main() -> int:
    src = {}
    #: 顺序即优先级：后面的同名键**不会**覆盖前面（先到先得），
    #: 所以把最新、最全的批次放前面；`ds_judge_multi.json` 是更早的那批（qwen25-1.5b 只在里面）。
    for f in ("ds_judge_api.json", "ds_judge_hf.json", "ds_judge_local3.json", "ds_judge_local.json",
              "ds_judge_multi2.json", "ds_judge_multi.json"):
        for k, v in load(D / f).items():
            if k in src:
                continue
            score = v.get("ds", v.get("gpt"))
            if score is None:
                continue
            n = int(v.get("n") or 610)
            src[k] = {"n": n, "score": float(score), "rate": round(float(score) / n * 100, 1),
                      "regex": v.get("regex"), "binary": v.get("binary")}
    rows = {}
    for name, keys in ALIAS.items():
        for k in keys:
            if k in src:
                rows[name] = dict(src[k], key=k)
                break
    meta = {
        "title": "610 题 · Flash 严判（统一裁判）",
        "judge": "deepseek-chat (DeepSeek Flash API), temperature 0, batch 10",
        "keys": "bench300-v3-1123.json",
        "rubric": "v=1 完全正确 / 0.5 部分正确 / 0 错、答非所问、含编造事实",
        "truncate": "q≤120 / ref≤160 / a≤320 字符",
        "note": "本题面/答案键/裁判下，商业 API 模型 82–96%，我方自训臂 22–32%；"
                "主力榜（regex v5.6）与这张表**不可互比**：regex 对头部 API 几乎与严判同分，"
                "对我方高估约 6–13 分（依赖裁判族）。",
        "rows": len(rows),
    }
    OUT.write_text(json.dumps({"meta": meta, "scores": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"✅ {OUT} · {len(rows)} 行")
    for name, v in sorted(rows.items(), key=lambda kv: -kv[1]["rate"]):
        print(f"  {name:<24}{v['score']:>7.1f}{v['rate']:>7.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
