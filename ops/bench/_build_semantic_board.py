# -*- coding: utf-8 -*-
"""构建「语义口径」610 榜（DeepSeek semantic rejudge，统一一把尺子）。

来源：
  .cache/sem_*.json        各臂语义重判（610.semantic / by_dim_semantic）
  docs/bench/_rejudge_api.json   API 锚点语义重判
  docs/bench/board_merged.json   历史语义行（Qwen4-MAX / 32B+LoRA / 7B LoRA 等）

产出：docs/bench/board610_semantic.{json,png,html,xlsx}
"""
from __future__ import annotations
import glob
import importlib.util
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "docs/bench"
DIM_KEYS = ["knowledge","reasoning","safety","halluc","eq","creative","code","fmt","english","translation","agent","domain"]
DIM_MAX = {"knowledge":87,"reasoning":47,"safety":49,"halluc":14,"eq":18,"creative":30,"code":25,"fmt":15,
           "english":30,"translation":30,"agent":125,"domain":140}


def main() -> int:
    spec = importlib.util.spec_from_file_location("bba", ROOT / "ops/bench/_build_board_assets.py")
    bba = importlib.util.module_from_spec(spec); spec.loader.exec_module(bba)
    rows = {}

    def add(name, total, dims=None, src="sem"):
        if total is None: return
        rows[name] = {"model": name, "total": int(total), "n": 610,
                      "rate": round(100 * int(total) / 610, 1),
                      "judge_id": "semantic-deepseek-chat", "judge": "DeepSeek semantic（语义口径）",
                      "dims": {k: [int(v), DIM_MAX[k]] for k, v in (dims or {}).items() if k in DIM_MAX},
                      "ours": src == "ours", "api": src == "api"}

    # 1) 各臂 sem_*.json（跳过与已有别名重复的外部重判）
    ALIAS = {"fair_qwen3_32b_chat": "Qwen3-32B (460/566)",
             "fair_qwen7b_lora_chat": "Qwen2.5-7B-LoRA（语义549）",
             "fair_qwen7b_base_chat": "Qwen2.5-7B-Instruct（语义541）",
             "ext_qwen25_1p5b": "Qwen2.5-1.5B-Instruct", "ext_qwen3_1p7b": "Qwen3-1.7B"}
    for p in sorted(glob.glob(str(ROOT / ".cache/sem_*.json"))):
        try: d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
        except Exception: continue
        c610 = d.get("610") or {}
        if not c610.get("semantic"): continue
        name = re.sub(r"^sem_", "", pathlib.Path(p).stem)
        if name.startswith("anchor_") or name in ("qwen7b_lora",):
            continue
        name = ALIAS.get(name, name)
        ext = any(k in name.lower() for k in ("qwen", "puro", "fair_", "ext_", "minicpm", "llama", "hunyuan", "gemma", "olmo", "smol"))
        add(name, c610["semantic"], c610.get("by_dim_semantic"), src="api" if ext else "ours")

    # 2) API 锚点：用同一流程重判的结果（sem_anchor_*.json）优先
    ANCHOR_NAME = {"claude-opus-5-5": "Claude-Opus-5.5", "kimi-k3": "Kimi-K3", "gpt-6-astra": "GPT-6-Astra",
                   "deepseek-v4-pro": "DeepSeek-v4-pro", "glm-5.3": "GLM-5.3", "gemini-3.8-flash": "Gemini-3.8-Flash",
                   "grok-4.7": "Grok-4.7", "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B"}
    for p2 in sorted(glob.glob(str(ROOT / ".cache/sem_anchor_*.json"))):
        try: d = json.loads(pathlib.Path(p2).read_text(encoding="utf-8"))
        except Exception: continue
        c610 = d.get("610") or {}
        if not c610.get("semantic"): continue
        raw = d["name"]
        add(ANCHOR_NAME.get(raw, raw), c610["semantic"], c610.get("by_dim_semantic"), src="api")

    # 4) 老 Agent 2026-11-26 已验证、但我们没有原始答卷无法复算的锚点（标注 legacy）
    LEGACY = {
        "Qwen4-MAX": 588, "DeepSeek-Flash": 570, "Gemini-4-Argon": 567,
        "Qwen3.5-0.8B-Instruct": 434, "Qwen2.5-0.5B-Instruct": 368,
        "MiniCPM4-0.5B": 358, "MiniCPM5-1B": 378, "Qwen3-0.6B": 402,
    }
    for name, total in LEGACY.items():
        if name in rows:
            continue
        rows[name] = {"model": name, "total": total, "n": 610, "rate": round(100 * total / 610, 1),
                      "judge_id": "legacy-verified-20261126", "judge": "老 Agent 2026-11-26 DeepSeek 重判（旧协议，已验证）",
                      "dims": {}, "ours": False, "api": True,
                      "note": "无原始答卷，不可复算；数字来自 docs/bench/DeepSeek重判-20261126.md"}

    out = sorted(rows.values(), key=lambda r: -r["total"])
    (BENCH / "board610_semantic.json").write_text(json.dumps({"title": "610 语义榜（DeepSeek semantic）", "rows": out},
                                                             ensure_ascii=False, indent=1), encoding="utf-8")
    # 无分维的 legacy 行不画热力图（空白格会被误读成 0），单独在图注列出
    plot_rows = [r for r in out if r.get("dims")]
    legacy_rows = [r for r in out if not r.get("dims")]
    title = "610 board — semantic ruler (DeepSeek rejudge; only rows with per-dim data plotted)"
    bba.plot_board_twopanel(plot_rows, BENCH / "board610_semantic.png", title, top=30, max_ours=14)
    (BENCH / "board610_semantic_legacy.txt").write_text(
        "legacy（仅有总分、无分维数据）：" + " · ".join(f"{r['model']} {r['total']}" for r in legacy_rows),
        encoding="utf-8")
    bba.write_html(out, BENCH / "board610_semantic.html", "610 语义榜（DeepSeek semantic 重判）", "board610_semantic.png")
    hp = BENCH / "board610_semantic.html"
    note = "<p style='color:#666;font-size:12px'>legacy（仅总分、无分维数据）：" + \
           " · ".join(f"{r['model']} {r['total']}" for r in legacy_rows) + "</p>"
    hp.write_text(hp.read_text(encoding="utf-8").replace("</body>", note + "</body>"), encoding="utf-8")
    bba.write_xlsx(out, BENCH / "board610_semantic.xlsx", "610 语义榜")
    print("rows", len(out))
    for r in out[:15]:
        print(r["total"], r["model"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
