# -*- coding: utf-8 -*-
"""把 2026-11-18 的离线重判结果写回榜单与答卷库

输入：`D:\from-laptop\_rejudge\<tag>\<tag>_rejudged_{v3,tool,supp,trick}.jsonl`
      （由 `ops/eval/_rejudge_610.py` 用当前判据 research/bench_judge.py 生成）
输出：① `docs/bench/answers/<tag>/` 存重判后的答卷（可复核）
      ② `docs/bench/board610.json` 对应行改成本次重判的总分/逐维/judge=v5.6，
         旧值留在 `note` 里（"榜上旧值 X（judge Y）"）
"""
from __future__ import annotations

import collections
import json
import pathlib
import shutil

REPO = pathlib.Path(__file__).resolve().parents[2]
BOARD = REPO / "docs/bench/board610.json"
ANS = REPO / "docs/bench/answers"
SRC = pathlib.Path(r"D:\from-laptop\_rejudge")

#: tag → 榜单里的 model 名（None = 不上榜，只归档答卷）
MAP = {
    "ms5": "armB_S16_B200k_ms5",
    "ms9": "ms9",
    "ms10": "ms10",
    "ms11": "ms11",
    "ms12": None,
    "ms13b": None,
    "ms14": "ms14",
    "sft_v1": "1.5B SFT v1 (50% 基座 + 194k SFT)",
    "sft_v2": "1.5B SFT v2 (50% 基座 + 213k)",
    "sft_v3": "1.5B SFT v3 (50% 基座 + 190k)",
    "sft_v4": "1.5B SFT v4 (56.7% 基座 + 190k)",
    "base91k": None,
}
DEN = {"knowledge": 87, "reasoning": 47, "safety": 49, "halluc": 14, "eq": 18,
       "creative": 30, "code": 25, "fmt": 15}


def row_from(tag: str) -> dict:
    d = SRC / tag
    per = collections.Counter()
    tot = {"v3": 0, "tool": 0, "supp": 0}
    dim_ok = collections.Counter()
    for suite in ("v3", "tool", "supp", "trick"):
        p = d / f"{tag}_rejudged_{suite}.jsonl"
        if not p.is_file():
            continue
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        ok = sum(1 for r in rows if r["ok"])
        if suite == "trick":
            per["trick"] = [ok, 20]
            continue
        tot[suite] = ok
        for r in rows:
            if r["ok"]:
                dim_ok[r["dim"]] += 1
    total = tot["v3"] + tot["tool"] + tot["supp"]
    dims = {k: [dim_ok[k], v] for k, v in DEN.items()}
    dims["agent"] = [tot["tool"], 125]
    for k, v in (("domain", 140), ("english", 30), ("translation", 30)):
        dims[k] = [dim_ok[k], v]
    return {"total": total, "v3": tot["v3"], "tool": tot["tool"], "kn": tot["supp"],
            "dims": dims, "trick": per.get("trick")}


def main() -> None:
    board = json.loads(BOARD.read_text(encoding="utf-8"))
    rows = {r["model"]: r for r in board["rows"]}
    report = []
    for tag, model in MAP.items():
        if not (SRC / tag).is_dir():
            print(f"  [skip] {tag} 没有重判产物")
            continue
        new = row_from(tag)
        # 归档重判后的答卷（带 ok_old，能看到翻案）
        dst = ANS / tag
        dst.mkdir(parents=True, exist_ok=True)
        for suite in ("v3", "tool", "supp", "trick"):
            p = SRC / tag / f"{tag}_rejudged_{suite}.jsonl"
            if p.is_file():
                shutil.copy2(p, dst / f"{tag}_610_{suite}_v56.jsonl")
        if model is None or model not in rows:
            print(f"  {tag:8s} {new['total']:3d}/610  （不上榜，仅归档）")
            continue
        r = rows[model]
        old = (r.get("total"), r.get("judge"))
        r.update({"total": new["total"], "v3": new["v3"], "tool": new["tool"], "kn": new["kn"],
                  "dims": new["dims"], "judge": "v5.6", "rate": round(100.0 * new["total"] / 610, 1)})
        note = r.get("note", "")
        note = note.split("· 榜上旧值")[0]
        r["note"] = f"{note}· 2026-11-18 按 v5.6 离线重判（榜上旧值 {old[0]}，judge {old[1]}）"
        report.append((model, old, new["total"]))
        print(f"  {tag:8s} {new['total']:3d}/610  （旧 {old[0]} / {old[1]}，{new['total']-old[0]:+d}）")

    board["rows"].sort(key=lambda r: (r.get("total") is None, -(r.get("total") or 0)))
    BOARD.write_text(json.dumps(board, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\nboard610.json 已更新：{len(report)} 行 → v5.6")


if __name__ == "__main__":
    main()
