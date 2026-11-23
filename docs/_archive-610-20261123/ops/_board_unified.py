# -*- coding: utf-8 -*-
"""统一卷排行榜：**直接用已有跑分**（不需要重跑任何臂）。

数据来源：每臂两份 jsonl —— 期中（`_bench_*`）与期末（`_final_*`），都读取后按 qid 合并，
再对 `bench_unified.json`（337 题）统一打分。

产物：
    docs/bench/排行榜-统一卷.md
    docs/bench/排行榜-统一卷.json
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
sys.path.insert(0, str(R))
from research.bench_judge import judge_item, report_dims, score_dim_eq, score_strict  # noqa: E402

UNIFIED = R / "docs" / "bench" / "bench_unified.json"
OUT_MD = R / "docs" / "bench" / "排行榜-统一卷.md"
OUT_JSON = R / "docs" / "bench" / "排行榜-统一卷.json"

SIZE = {"qwen08base": "0.8B", "hunyuan-05b": "0.5B"}


def size_of(arm: str) -> str:
    if arm.startswith("M500L") or arm.startswith("M500"):
        return "500M"
    if arm in ("qwen08base",):
        return "0.8B"
    if arm in ("hunyuan-05b",):
        return "0.5B"
    if arm.startswith("r22L"):
        return "250M"
    return "336M"


def main() -> int:
    items = {it["uid"]: it for it in json.loads(UNIFIED.read_text(encoding="utf-8"))}
    items_by_src = {"midterm": {it["id"]: it for it in items.values() if it["src"] == "midterm"},
                    "final": {it["id"]: it for it in items.values() if it["src"] == "final"}}
    #: 用 (src, qid) 定位：期中/期末各自编号，空格不一
    by_src_qid = {(it["src"], it["id"]): it for it in items.values()}
    print(f"统一卷 {len(items)} 题 · 维度 {report_dims()}")

    #: ⚠️ 外部基线的**期中**成绩不在 `_bench_qwen08base.jsonl` 里，而是混在 `_bench200b_*.jsonl`
    #: 这类**多模型文件**里（一个文件里有很多 model 字段）。第一版只 glob 了"每臂一个文件"，
    #: 结果统一卷里漏掉 qwen08base / hunyuan-05b。这里把榜单脚本的 MIDTERM_FILES 也一起扫。
    import importlib.util
    _spec = importlib.util.spec_from_file_location("_b2e", R / "ops" / "_board_two_exams.py")
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    multi_paths = [G / f for f in _mod.MIDTERM_FILES if (G / f).is_file()]
    multi_recs: dict[str, dict] = {}
    for mp in multi_paths:
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["qid"] in items_by_src["midterm"]:
                multi_recs.setdefault(d.get("model") or "?", {}).setdefault(d["qid"], d)

    cand = sorted(p.name for p in G.glob("*.jsonl")
                  if p.name.startswith(("_bench_", "_final_", "_l9_bench_", "_l9_final_")))
    #: 臂名 → 两份文件
    files: dict[str, dict[str, pathlib.Path]] = collections.defaultdict(dict)
    for name in cand:
        for prefix, src, kind in (("_l9_bench_", "midterm", "mid"), ("_l9_final_", "final", "fin"),
                                  ("_bench_", "midterm", "mid"), ("_final_", "final", "fin")):
            if name.startswith(prefix):
                arm = name[len(prefix):-len(".jsonl")]
                files[arm][kind] = G / name
                break

    rows = []
    partial: list[dict] = []
    for arm in sorted(set(files) | set(multi_recs)):
        k = files.get(arm, {})
        recs = {}
        for kind, src in (("mid", "midterm"), ("fin", "final")):
            p = k.get(kind)
            if not p or not p.is_file():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                it = by_src_qid.get((src, d["qid"]))
                if it is not None:
                    recs.setdefault(it["uid"], d)
        if arm in multi_recs:
            for qid, d in multi_recs[arm].items():
                it = by_src_qid.get(("midterm", qid))
                if it is not None:
                    recs.setdefault(it["uid"], d)
        #: ⚠️ 综合排名必须**同题同维**才可比：只跑过期末（没有 creative 题）的臂，
        #: 维度数少一个，维度等权天然被抬高。所以统一卷只收**覆盖 ≥95%** 的臂，
        #: 其余单独列成“覆盖不足（不入榜）”。
        if len(recs) < len(items) * 0.95:
            partial.append({"arm": arm, "cover": len(recs),
                            "ndim": len({items[u]["dim"] for u in recs})})
            continue
        ok, n = score_strict(items, {u: r for u, r in recs.items()})
        eq, _ = score_dim_eq(items, {u: r for u, r in recs.items()})
        dim_ok, dim_n = collections.Counter(), collections.Counter()
        for u, r in recs.items():
            d = items[u]["dim"]
            dim_n[d] += 1
            if judge_item(items[u], r.get("text") or "", r.get("stop_why") or "eos")["ok"]:
                dim_ok[d] += 1
        rows.append({"arm": arm, "size": size_of(arm), "cover": len(recs), "n": n,
                     "strict": round(ok / n * 100, 1), "strict_n": f"{ok}/{n}",
                     "dimeq": round(eq, 1),
                     #: ⚠️ 网页的 `cell()` 会读 `dims[d].pct.toFixed(1)`，这里**必须**带 pct，
                     #: 否则 /board 直接抛 "Cannot read properties of undefined (reading 'toFixed')"。
                     #: 同时补齐网页还会读的字段：note / fmt / strict_n / n。
                     "note": "统一卷（期中未训 219 + 期末 118）",
                     "fmt": None,
                     "fmt_n": "—",
                     "dims": {d: {"ok": dim_ok[d], "n": dim_n[d],
                                  "pct": round(dim_ok[d] / dim_n[d] * 100, 1) if dim_n[d] else 0.0}
                              for d in report_dims() if dim_n[d]}})
    rows.sort(key=lambda r: -r["dimeq"])

    dims = report_dims()
    L = ["# 排行榜（统一卷 337 题）", "",
         "> 卷子：**期中 219（已排除训练过的 81 题）+ 期末 118（零重合）= 337 题**，维度按判据 `MERGE` 归并成 9 维。",
         "> 分数**沿用已有跑分**（没有重跑任何臂）：把每臂的期中/期末两份 jsonl 合起来、对统一卷重算。",
         "> 口径：判据 v2 + 代码净化闸；维度等权 = 9 个能力维各算率再平均。", "",
         "| # | 臂 | 规模 | 覆盖 | 维度等权 | 逐题 | " + " | ".join(f"`{d}`" for d in dims) + " |",
         "|---" * (len(dims) + 5) + "|"]
    for i, r in enumerate(rows, 1):
        cells = " | ".join(f'{r["dims"][d]["ok"]}/{r["dims"][d]["n"]}' if d in r["dims"] else "—"
                           for d in dims)
        L.append(f'| {i} | `{r["arm"]}` | {r["size"]} | {r["cover"]}/{len(items)} | '
                 f'**{r["dimeq"]}%** | {r["strict"]}% | {cells} |')
    for r in rows:
        for d in dims:
            r["dims"].setdefault(d, {"ok": 0, "n": 0, "pct": 0.0})
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    payload = {"items": len(items), "dims": dims, "rows": rows}
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    #: 把统一卷挂进**网页读的那份** `排行榜.json`（键名 `unified`），
    #: 期中/期末两个键保持不动 —— 用户要求"期中期末也别删"。
    board_json = R / "docs" / "bench" / "排行榜.json"
    if board_json.is_file():
        board = json.loads(board_json.read_text(encoding="utf-8"))
        board["unified"] = {"title": f"统一卷 · {len(items)} 题（期中未训 219 + 期末 118，按判据 MERGE 归并 9 维）",
                            "items": len(items), "dims": dims, "rows": rows}
        board_json.write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"✓ 已把 unified 挂进 {board_json.name}（原有 midterm/final 未动）")
    if partial:
        L += ["", "## 覆盖不足（不进榜 · 只作参考）", "",
              "> 这些臂没跑全 337 题，维度数比别人少，**维度等权不可比**。", "",
              "| 臂 | 覆盖 | 维度数 |", "|---|---:|---:|"]
        for r in sorted(partial, key=lambda x: -x["cover"]):
            L.append(f'| `{r["arm"]}` | {r["cover"]}/{len(items)} | {r["ndim"]} |')
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"→ {OUT_MD}（{len(rows)} 个臂入榜 · {len(partial)} 个覆盖不足）")
    for i, r in enumerate(rows[:8], 1):
        print(f"  {i:>2} {r['arm']:<14}{r['size']:>6}  维度等权 {r['dimeq']:>5}%  逐题 {r['strict']:>5}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
