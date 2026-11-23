# -*- coding: utf-8 -*-
"""离线重判：把已归档的逐题答卷按**当前**判据（research/bench_judge.py）重新打分（2026-11-18）

为什么需要：判据换代（v3 → v5.6）后，同一批答案能差 15–30 分；榜上十几行还是旧判据的数，
而重跑推理要 GPU 小时。逐题答卷里有 `q` 和 `text`，题库里有 `check`，所以可以**纯文本重判**，
不需要模型、不需要 GPU。

对齐方式：用题面 `q` 做键（jsonl 与题库的 qid 编号体系不完全一致，q 是唯一的）。

用法：
    python ops/eval/_rejudge_610.py --name ms5 --v3 <v3.jsonl> --tool <tool.jsonl> --supp <supp.jsonl> [--trick <trick.jsonl>]
    python ops/eval/_rejudge_610.py --name ms5 --dir <目录>     # 目录里按 *_610_{v3,tool,supp,trick}.jsonl 找

输出：<dir>/<name>_rejudged.jsonl（逐题，含新旧 ok 对比）+ 终端汇总（新总分 / 各段 / 逐维 / 翻案题数）。
"""
from __future__ import annotations

import argparse
import os
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.bench_judge import judge_item  # noqa: E402

_EXT = pathlib.Path(os.environ.get("RJ_BENCH", r"D:\from-laptop"))
_ALT = pathlib.Path("/root/autodl-tmp/bench")
def _bench(name: str) -> pathlib.Path:
    for p in (_EXT / f"_bench_{name}.json", _ALT / f"{name}.json"):
        if p.exists():
            return p
    return _EXT / f"_bench_{name}.json"

BENCH = {
    "v3": ROOT / "docs/bench/bench300-v3.json",
    "tool": _bench("tool_125"),
    "supp": _bench("supp_200"),
    "trick": _bench("trick_20"),
}

DIMS = {"knowledge": 87, "reasoning": 47, "safety": 49, "halluc": 14, "eq": 18,
        "creative": 30, "code": 25, "fmt": 15}


def load_items() -> dict[str, dict[str, dict]]:
    """按 suite 载入题库，并把 v3 里的 agent 维剔掉（610 的 v3 是 285 题）。"""
    out: dict[str, dict[str, dict]] = {}
    for suite, path in BENCH.items():
        items = json.loads(path.read_text(encoding="utf-8"))
        if suite == "v3":
            items = [it for it in items if it.get("dim") != "agent"]
        out[suite] = {it["q"]: it for it in items}
        print(f"  题库 {suite}: {len(out[suite])} 题  ({path.name})")
    return out


def rejudge_suite(suite: str, path: pathlib.Path, items: dict[str, dict]) -> tuple[list[dict], dict]:
    rows, missing, flipped = [], 0, 0
    per = collections.Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        it = items.get(r.get("q", ""))
        if it is None:
            missing += 1
            v_old = bool(r.get("ok"))
            v = {"ok": v_old, "why": r.get("why", "题面未在题库中找到，保留旧判定")}
        else:
            try:
                v = judge_item(it, r.get("text", ""))
            except Exception as exc:  # noqa: BLE001
                v = {"ok": False, "why": f"judge error {type(exc).__name__}: {exc}"}
        old = bool(r.get("ok"))
        if old != v["ok"]:
            flipped += 1
        per[it["dim"] if it else r.get("dim")] += 1 if v["ok"] else 0
        rows.append({**r, "ok": v["ok"], "why": v.get("why", ""), "ok_old": old})
    info = {"n": len(rows), "ok": sum(1 for r in rows if r["ok"]),
            "ok_old": sum(1 for r in rows if r["ok_old"]), "flipped": flipped,
            "missing_items": missing, "per_dim": dict(per)}
    return rows, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--dir", required=True, help="输出目录；也用来找输入文件")
    ap.add_argument("--v3")
    ap.add_argument("--tool")
    ap.add_argument("--supp")
    ap.add_argument("--trick")
    a = ap.parse_args()

    d = pathlib.Path(a.dir)
    print(f"[{a.name}] 载入题库…")
    items = load_items()

    res, tot_new, tot_old = {}, 0, 0
    for suite in ("v3", "tool", "supp", "trick"):
        p = getattr(a, suite)
        if not p:
            cand = sorted(d.glob(f"*_{suite}.jsonl"))
            if not cand:
                continue
            p = str(cand[0])
        path = pathlib.Path(p)
        if not path.is_file():
            print(f"  跳过 {suite}（没有 {path}）")
            continue
        rows, info = rejudge_suite(suite, path, items[suite])
        res[suite] = info
        if suite != "trick":
            tot_new += info["ok"]
            tot_old += info["ok_old"]
        out = d / f"{a.name}_rejudged_{suite}.jsonl"
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                       encoding="utf-8")
        print(f"  {suite:5s} {info['ok']:3d}/{info['n']:3d}  旧 {info['ok_old']:3d}"
              f"  翻案 {info['flipped']:3d}  缺题面 {info['missing_items']}"
              f"  → {out.name}")

    per = collections.Counter()
    for suite in ("v3", "tool", "supp"):
        for k, v in res.get(suite, {}).get("per_dim", {}).items():
            per[k] += v
    print(f"\n[{a.name}] 新总分 {tot_new}/610 ({100.0*tot_new/610:.1f}%) · 旧 {tot_old}/610"
          f" · 差 {tot_new - tot_old:+d}")
    print("  逐维：" + "  ".join(f"{k} {per.get(k,0)}/{v}" for k, v in DIMS.items())
          + f"  工具 {res.get('tool',{}).get('ok',0)}/125")
    if "trick" in res:
        print(f"  trick {res['trick']['ok']}/20")


if __name__ == "__main__":
    main()
