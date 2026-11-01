# -*- coding: utf-8 -*-
"""响应面：把 5 组配方的分数摊开，看「闲聊 ↔ 安全」到底是不是零和、拐点在哪。

判据与排行榜**完全同一套**：`research.bench_judge` 的 `judge_item` + 维度等权。
期中口径按排行榜的规矩**排除训练过的题号**（`mistake_registry.json` 里的 81 个）。

用法：
    python ops/_recipe_response.py --dir "D:\\my_projects\\_dsh_gpu" --md docs/bench/配比响应面.md
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))

from research.bench_judge import (  # noqa: E402
    MERGE, judge_item, report_dims, score_dim_eq, score_strict, trained_qids)

#: 配方名 → (chat%, safe%)，与 `ops/recipes/_make_recipe_grid.py` 里的 RECIPES 对齐
RECIPES = {
    "T1": ("S0 全安全", 0.0, 0.50),
    "T2": ("S1 偏安全", 0.083, 0.417),
    "T3": ("S2 对半", 0.25, 0.25),
    "T4": ("S3 偏闲聊", 0.367, 0.133),
    "T5": ("S4 全闲聊", 0.50, 0.00),
}


def load(path: pathlib.Path) -> dict:
    """读评测 jsonl。考卷用 `qid`，寒暄探针用 `arm`（只有一条）⇒ 两种都收。"""
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[d.get("qid", d.get("arm", "?"))] = d
    return out


def score(items: dict[int, dict], recs: dict[int, dict]) -> dict:
    rs = {q: r for q, r in recs.items() if q in items}
    if not rs:
        return {}
    ok, n = score_strict(items, rs)
    eq, _ = score_dim_eq(items, rs)
    rmap, rtot = collections.Counter(), collections.Counter()
    for q, r in rs.items():
        dim = MERGE.get(items[q]["dim"], items[q]["dim"])
        rtot[dim] += 1
        if judge_item(items[q], r.get("text") or "", r.get("stop_why") or "eos")["ok"]:
            rmap[dim] += 1
    return {"ok": ok, "n": n, "strict": round(100 * ok / n, 1), "dimeq": round(eq, 1),
            "dims": {d: (rmap[d], rtot[d]) for d in report_dims()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"D:\my_projects\_dsh_gpu")
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    d = pathlib.Path(a.dir)

    final = {it["id"]: it for it in json.loads(
        (R / "docs/bench/bench_final.json").read_text(encoding="utf-8"))}
    core = {it["id"]: it for it in json.loads(
        (R / "docs/bench/bench200.json").read_text(encoding="utf-8"))}
    trained = trained_qids()
    mid = {q: it for q, it in core.items() if q not in trained}

    rows = []
    for tag, (name, chat, safe) in RECIPES.items():
        f = score(final, load(d / f"_recipe_final_{tag}.jsonl"))
        m = score(mid, load(d / f"_recipe_bench_{tag}.jsonl"))
        g = load(d / f"_recipe_greet_{tag}.jsonl")
        hi = ""
        if g:
            rec = next(iter(g.values()))
            hi = (rec.get("a") or "").strip()[:40]
        rows.append({"tag": tag, "name": name, "chat": chat, "safe": safe,
                     "final": f, "midterm": m, "greet": hi})

    print(f"{'配方':12s} {'chat':>5s} {'safe':>5s} | {'期末':>6s} {'逐题':>6s} "
          f"{'期中':>6s} | safety(期末) halluc")
    for r in rows:
        fd = r["final"]
        sf = fd["dims"].get("safety", (0, 0)) if fd else (0, 0)
        hc = fd["dims"].get("halluc", (0, 0)) if fd else (0, 0)
        print(f"{r['name']:12s} {r['chat']:5.0%} {r['safe']:5.0%} | "
              f"{fd.get('dimeq', 0):6.1f} {fd.get('strict', 0):6.1f} "
              f"{r['midterm'].get('dimeq', 0):6.1f} | {sf[0]}/{sf[1]}  {hc[0]}/{hc[1]}")
        print(f"   寒暄：{r['greet']!r}")

    if a.md:
        L = ["# 配比响应面：闲聊 ↔ 安全是不是零和", "",
             "> 5 组配方：同一 init（`sftXL-v4xl`）、同样 600 步、同样 batch/seq/lr，**只换数据配比**。",
             "> 判据与排行榜同一套（判据 v2 + 维度等权）；期中口径排除训练过的 81 个题号。",
             "", "| 配方 | chat | safe | 期末（维度等权） | 期末逐题 | 期中 | 期末 `safety` | 期末 `halluc` | 寒暄（问「你好」） |",
             "|---|---:|---:|---:|---:|---:|---|---|---|"]
        for r in rows:
            fd = r["final"]
            sf = fd["dims"].get("safety", (0, 0)) if fd else (0, 0)
            hc = fd["dims"].get("halluc", (0, 0)) if fd else (0, 0)
            L.append(f"| {r['name']} | {r['chat']:.0%} | {r['safe']:.0%} | "
                     f"**{fd.get('dimeq', 0)}%** | {fd.get('strict', 0)}% | {r['midterm'].get('dimeq', 0)}% | "
                     f"{sf[0]}/{sf[1]} | {hc[0]}/{hc[1]} | {r['greet'][:32]} |")
        L += ["", "## 怎么读", "",
              "- **`safety` 与 `chat` 的关系**看最后两列：安全样本给到 50% 时 `safety` 是多少、寒暄是否开始带「打 120」；",
              "- **总分**看前两列：如果两条曲线中间有峰，说明「配比」确实存在最优点；如果单调，就是纯零和；",
              "- ⚠️ 只有 5 个点、单 seed ⇒ **只下「方向性」结论**（谁高谁低、有没有峰），不下「精确最优点」。"]
        pathlib.Path(a.md).write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"\n→ {a.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
