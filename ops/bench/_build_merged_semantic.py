# -*- coding: utf-8 -*-
"""把合并榜（board_merged）改成统一语义口径：所有行的分数都换成 DeepSeek 语义重判分。"""
from __future__ import annotations
import importlib.util, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "docs/bench"

# 1) 今日统一重判（可复算）：锚点
ANCHOR = {"claude-opus-5-5": "Claude-Opus-5.5", "kimi-k3": "Kimi-K3", "gpt-6-astra": "GPT-6-Astra",
          "deepseek-v4-pro": "DeepSeek-v4-pro", "glm-5.3": "GLM-5.3", "gemini-3.8-flash": "Gemini-3.8-Flash",
          "grok-4.7": "Grok-4.7", "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B"}
# 2) legacy 语义（老 Agent 11/26 验证，无答卷）
LEGACY = {"Qwen4-MAX": 588, "DeepSeek-Flash": 570, "Gemini-4-Argon": 567, "Qwen3-32B + OSS LoRA": 574,
          "MiniCPM5-1B": 378, "Qwen3.5-0.8B-Instruct": 434, "Qwen2.5-0.5B-Instruct": 368,
          "MiniCPM4-0.5B": 358, "Qwen3-0.6B": 402, "Hunyuan-0.5B": 211, "Llama-3.2-1B": 253,
          "Gemma-3-270M": 147, "SmolLM2-360M-Instruct": 99, "OLMo-1B": 49,
          "R1-Distill-1.5B": 213, "Qwen2.5-1.5B LoRA": 415, "R1-Distill-7B": 255}
# 3) 语义重判文件（可复算）
SEM_ALIAS = {"fair_qwen3_32b_chat": ("Qwen3-32B", "今日重判"),
             "fair_qwen7b_lora_chat": ("Qwen2.5-7B LoRA", "今日重判"),
             "fair_qwen7b_base_chat": ("Qwen2.5-7B-Instruct", "今日重判"),
             "ext_qwen25_1p5b": ("Qwen2.5-1.5B-Instruct", "今日重判"),
             "ext_qwen3_1p7b": ("Qwen3-1.7B", "今日重判"),
             "puro_sft": ("Puro-2B-SFT", "今日重判"), "puro": ("Puro-2B-Base", "今日重判"),
             "legal304": ("OSS-1.5B-Legal", "今日重判"), "t2r": ("OSS-1.5B-t2r", "今日重判")}

DIMKEY = ["knowledge","reasoning","safety","halluc","eq","creative","code","fmt","english","translation","agent","domain"]


def main() -> int:
    rows = {}

    DIM_MAX = {"knowledge":87,"reasoning":47,"safety":49,"halluc":14,"eq":18,"creative":30,"code":25,"fmt":15,"english":30,"translation":30,"agent":125,"domain":140}

    def norm_dims(dims):
        out = {}
        for k, v in (dims or {}).items():
            if isinstance(v, (list, tuple)) and len(v) == 2:
                out[k] = [int(v[0]), int(v[1])]
            elif k in DIM_MAX:
                out[k] = [int(v), DIM_MAX[k]]
        return out

    def add(name, total, dims=None, src="今日重判"):
        rows[name] = {"model": name, "total": total, "dims": norm_dims(dims), "src": src,
                      "n": 610, "rate": round(100 * total / 610, 1)}

    # 锚点（带分维）
    for p in (ROOT / ".cache").glob("sem_anchor_*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        raw = d["name"]
        c = d.get("610") or {}
        if not c.get("semantic"): continue
        add(ANCHOR.get(raw, raw), c["semantic"], c.get("by_dim_semantic"), "今日重判")
    # 其它可复算语义文件
    for p in (ROOT / ".cache").glob("sem_*.json"):
        stem = p.stem[4:]
        if stem.startswith("anchor_"): continue
        if stem not in SEM_ALIAS: continue
        name = SEM_ALIAS[stem][0]
        d = json.loads(p.read_text(encoding="utf-8"))
        c = d.get("610") or {}
        if not c.get("semantic"): continue
        add(name, c["semantic"], c.get("by_dim_semantic"), "今日重判")
    # legacy
    for name, total in LEGACY.items():
        rows.setdefault(name, {"model": name, "total": total, "dims": {}, "src": "legacy 11/26",
                               "n": 610, "rate": round(100 * total / 610, 1)})
    out = sorted(rows.values(), key=lambda r: -r["total"])

    # 图（灰格 = legacy 无分维）
    spec = importlib.util.spec_from_file_location("bs", ROOT / "ops/bench/_build_semantic_board.py")
    bs = importlib.util.module_from_spec(spec); spec.loader.exec_module(bs)
    bs.plot_semantic([{**r, "ours": r["model"].startswith("OSS-1.5B")} for r in out],
                     BENCH / "board_merged.png",
                     "610 board — semantic ruler (all rows = DeepSeek semantic; grey = legacy, no per-dim)")

    # html / xlsx
    hdr = "".join(f"<th>{c}</th>" for c in ["知识","推理","安全","抗幻觉","共情","创作","代码","格式","英语","翻译","工具","领域"])
    trs = []
    for i, r in enumerate(out, 1):
        cls = " class='ours'" if r["model"].startswith("OSS-1.5B") else ""
        cells = "".join(f"<td>{(r['dims'].get(k) or ['—'])[0]}</td>" for k in DIMKEY)
        trs.append(f"<tr{cls}><td>{i}</td><td class='m'>{r['model']}</td><td>{r['total']}</td><td>{r['src']}</td>{cells}</tr>")
    html = ("<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>610 语义榜</title>"
            "<style>body{font-family:sans-serif;margin:20px}table{border-collapse:collapse;font-size:12px}"
            "th,td{border:1px solid #ddd;padding:3px 6px;text-align:right}th{background:#f4f5f7}"
            "td.m{text-align:left}tr.ours td{font-weight:650;color:#c94f37}</style></head><body>"
            f"<h1>610 榜（统一语义口径）</h1><img src='board_merged.png' style='max-width:1400px;width:100%'>"
            "<p style='color:#666;font-size:12px'>所有分数 = DeepSeek 语义重判；「今日重判」可复算，「legacy 11/26」为老 Agent 验证值（无答卷）。</p>"
            f"<table><tr><th>#</th><th>模型</th><th>语义分</th><th>来源</th>{hdr}</tr>{''.join(trs)}</table></body></html>")
    (BENCH / "board_merged.html").write_text(html, encoding="utf-8")

    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment
    wb = Workbook(); ws = wb.active; ws.title = "语义榜"
    ws.append(["#", "模型", "语义分", "来源"] + DIMKEY)
    for c in ws[1]: c.font = Font(bold=True)
    for i, r in enumerate(out, 1):
        ws.append([i, r["model"], r["total"], r["src"]] + [(r['dims'].get(k) or ["—"])[0] for k in DIMKEY])
    for c in ws["B"]: c.alignment = Alignment(horizontal="left")
    wb.save(BENCH / "board_merged.xlsx")
    (BENCH / "board_merged.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("rows", len(out))
    for r in out[:12]: print(r["total"], r["model"], r["src"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
