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


def plot_semantic(rows, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    rows = sorted(rows, key=lambda r: -(r.get("total") or 0))
    dims = ["knowledge","reasoning","safety","halluc","eq","creative","code","fmt","english","translation","agent","domain"]
    cn = ["知识","推理","安全","抗幻觉","共情","创作","代码","格式","英语","翻译","工具","领域"]
    nmax = {"knowledge":87,"reasoning":47,"safety":49,"halluc":14,"eq":18,"creative":30,"code":25,"fmt":15,"english":30,"translation":30,"agent":125,"domain":140}
    n = len(rows)
    fig = plt.figure(figsize=(16.5, max(6.0, 0.30 * n + 2.2)))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.02)
    ax = fig.add_subplot(gs[0]); axh = fig.add_subplot(gs[1])
    names = [r["model"] if len(r["model"]) <= 26 else r["model"][:25] + "…" for r in rows][::-1]
    vals = [r["total"] for r in rows][::-1]
    def _family(name):
        low = name.lower()
        if name.startswith("OSS-1.5B"):
            return "OSS 自研", "#c94f37"
        if low.startswith("gpt"):
            return "GPT", "#2e7d32"
        if low.startswith("claude"):
            return "Claude", "#e65100"
        if low.startswith("gemini"):
            return "Gemini", "#1565c0"
        if name.startswith("Qwen"):
            return "Qwen", "#00897b"
        if name.startswith("DeepSeek"):
            return "DeepSeek", "#0d47a1"
        if name.startswith("Kimi"):
            return "Kimi", "#29b6f6"
        if name.startswith("GLM"):
            return "GLM", "#8d6e63"
        if name.startswith("Grok"):
            return "Grok", "#455a64"
        return "其它", "#7d8899"

    colors = []
    seen = {}
    for r in rows[::-1]:
        fam, col = _family(r["model"])
        if not r.get("dims"):
            col = "#aaaaaa"
        colors.append(col)
        seen.setdefault(fam, col)
    ax.barh(names, vals, color=colors)
    ax.set_ylim(-0.5, n - 0.5)   # 与热力图行严格对齐（默认 margin 会让两者错位）
    ax.legend(handles=[Patch(facecolor=c, label=l) for l, c in seen.items()],
              loc="lower right", fontsize=6.5, frameon=False, ncol=2)
    for y, v in enumerate(vals):
        ax.text(v + 4, y, str(v), va="center", fontsize=7.5)
    ax.set_xlim(0, max(vals) * 1.13); ax.set_xlabel("610", fontsize=8)
    ax.tick_params(labelsize=7.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title("总分", fontsize=10)
    # heatmap（缺失 = 灰格 + —）
    for j, d in enumerate(dims):
        for i, r in enumerate(rows[::-1]):
            v = (r.get("dims") or {}).get(d)
            if v:
                pct = v[0] / nmax[d]
                axh.add_patch(plt.Rectangle((j, i - 0.5), 1, 1, color=plt.cm.YlGnBu(0.08 + 0.85 * pct)))
                axh.text(j + 0.5, i, str(v[0]), ha="center", va="center", fontsize=6.5,
                         color="white" if pct > 0.55 else "#222")
            else:
                axh.add_patch(plt.Rectangle((j, i - 0.5), 1, 1, color="#e6e6e6"))
                axh.text(j + 0.5, i, "—", ha="center", va="center", fontsize=6.5, color="#999")
    axh.set_xlim(0, len(dims)); axh.set_ylim(-0.5, n - 0.5)
    axh.set_xticks([j + 0.5 for j in range(len(dims))]); axh.set_xticklabels([f"{c}/{nmax[d]}" for c, d in zip(cn, dims)], fontsize=7)
    axh.set_yticks([]); axh.tick_params(axis="x", rotation=0)
    for sp in axh.spines.values(): sp.set_visible(False)
    axh.set_title("分维通过数（灰 = legacy 无数据）", fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(out, dpi=150); plt.close(fig)
    print("saved", out.name)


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
    title = "610 board — semantic ruler (DeepSeek rejudge; grey = legacy, no per-dim data)"
    plot_semantic(out, BENCH / "board610_semantic.png", title)
    legacy_rows = [r for r in out if not r.get("dims")]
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
