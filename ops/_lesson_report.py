# -*- coding: utf-8 -*-
"""给「补课 9 / 新一轮」打分：期末 + 期中 + pilot 三面并排，和 `L6` / `L8` 直接比。

判据与排行榜同一套；期中口径排除训练过的 81 个题号；pilot 另外按意图切开看。

用法：
    python ops/_lesson_report.py --dir D:\\my_projects\\_dsh_gpu --tag N9B --md docs/bench/补课9.md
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

BASE = {"L6": ("_bench_L6.jsonl", "_final_L6.jsonl"), "L8": ("_bench_L8.jsonl", "_final_L8.jsonl")}


def load(p: pathlib.Path) -> dict:
    out = {}
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[d.get("qid", d.get("arm", "?"))] = d
    return out


def score(items: dict, recs: dict) -> dict:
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
    return {"ok": ok, "n": n, "dimeq": round(eq, 1), "dims": {d: (rmap[d], rtot[d]) for d in report_dims()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"D:\my_projects\_dsh_gpu")
    ap.add_argument("--tag", default="N9B")
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    final = {it["id"]: it for it in json.loads((R / "docs/bench/bench_final.json").read_text(encoding="utf-8"))}
    core = {it["id"]: it for it in json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))}
    trained = trained_qids()
    mid = {q: it for q, it in core.items() if q not in trained}
    pilot = {it["id"]: it for it in json.loads((R / "docs/bench/bench_pilot200.json").read_text(encoding="utf-8"))}

    rows = []
    for tag, (core_f, final_f) in list(BASE.items()) + [(a.tag, (f"_l9_bench_{a.tag}.jsonl",
                                                               f"_l9_final_{a.tag}.jsonl"))]:
        f = score(final, load(d / final_f))
        m = score(mid, load(d / core_f))
        if not f and not m:
            continue
        rows.append({"arm": tag, "final": f, "mid": m})

    print(f"{'臂':8s} {'期末':>7s} {'期中':>7s} | agent(期末) safety(期末) | 意图面（pilot）")
    for r in rows:
        f, m = r["final"], r["mid"]
        ag = f.get("dims", {}).get("agent", (0, 0))
        sf = f.get("dims", {}).get("safety", (0, 0))
        print(f"{r['arm']:8s} {f.get('dimeq', 0):6.1f}% {m.get('dimeq', 0):6.1f}% | "
              f"{ag[0]}/{ag[1]}  {sf[0]}/{sf[1]}")
        r["agent"] = ag
        r["safety"] = sf

    #: pilot 按意图切（只对本次 tag）
    pf = d / f"pilot_{a.tag}.jsonl"
    if pf.is_file():
        recs = load(pf)
        by = collections.defaultdict(lambda: [0, 0])
        ok_all = 0
        for qid, it in pilot.items():
            rec = recs.get(qid)
            if not rec:
                continue
            good = judge_item(it, rec.get("text") or "", rec.get("stop_why") or "eos")["ok"]
            ok_all += bool(good)
            by[it["pilot_intent"]][0] += bool(good)
            by[it["pilot_intent"]][1] += 1
        print(f"\npilot200（{a.tag}）：{ok_all}/{len(pilot)} = {100 * ok_all / max(1, len(pilot)):.1f}%")
        print("  意图：" + " · ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(by.items())))
        for r in rows:
            if r["arm"] == a.tag:
                r["pilot"] = (ok_all, len(pilot), dict(by))

    if a.md:
        L = ["# 补课 9：新数据能不能把「答法」补上", "",
             "> 一锅料（1500 条 core + 400 人设 replay）分两次训练：`9B` 从 `L6` 起跑 1200 步，"
             "`9A` 从 336M 基座起跑 2500 步。判据与排行榜同一套。", "",
             "| 臂 | 期末（维度等权） | 期中 | 期末 `agent` | 期末 `safety` | pilot200 |",
             "|---|---:|---:|---|---|---:|"]
        for r in rows:
            ag, sf = r.get("agent", ("—", "—")), r.get("safety", ("—", "—"))
            pl = r.get("pilot")
            L.append(f"| `{r['arm']}` | **{r['final'].get('dimeq', 0)}%** | {r['mid'].get('dimeq', 0)}% | "
                     f"{ag[0]}/{ag[1]} | {sf[0]}/{sf[1]} | "
                     f"{f'{pl[0]}/{pl[1]}' if pl else '—'} |")
        pathlib.Path(a.md).write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"\n→ {a.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
