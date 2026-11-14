# -*- coding: utf-8 -*-
"""把今天两个臂并入「期中」段（2026-11-14 17:45）

期中卷 = bench200.json（300）− 训练过的 81 = 219 题，与榜里的 `midterm.items` 一致。
我们跑的正是这 300 题，所以覆盖率 219/219。
期末（118）与统一卷（337）需要另一批 qid（4xxx），本次未跑，保持原样。
"""
from __future__ import annotations

import json
import pathlib
import sys

R = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, str(R))
from research.bench_judge import (judge_format, rates, report_dims,  # noqa: E402
    score_dim_eq, score_strict, trained_qids)

ARMS = {
    "armB_S16_B200k_ms5": (pathlib.Path(r"D:\from-laptop\_021_eval\_bench_local_armB_S16_B200k_ms5.jsonl"),
                           ("500M", "我们 · ms5 定稿（610: 131 · 情商 9/18）")),
    "armB_S16_B200k_ms9": (pathlib.Path(r"D:\from-laptop\_021_eval\_bench_local_armB_S16_B200k_ms9.jsonl"),
                           ("500M", "我们 · ms9 代码题库 300 题（Easy 1/20）")),
}


def main() -> int:
    trained = trained_qids()
    raw = json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))
    raw = raw if isinstance(raw, list) else raw["items"]
    items = {it["id"]: it for it in raw if it["id"] not in trained}
    dims = report_dims()
    print(f"期中口径：{len(raw)} − {len(trained)} = {len(items)} 题")

    bp = R / "docs/bench/排行榜.json"
    board = json.loads(bp.read_text(encoding="utf-8"))
    sec = board["midterm"]
    rows = sec["rows"]
    print(f"原期中榜：{len(rows)} 行")

    for arm, (p, (size, note)) in ARMS.items():
        if not p.is_file():
            print("缺", p)
            continue
        recs = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["qid"] in items:
                recs.setdefault(d["qid"], d)
        cov = len(recs) / len(items)
        print(f"{arm}: {len(recs)}/{len(items)}（{cov:.0%}）")
        if cov < 0.9:
            print("  覆盖率不足，跳过")
            continue
        ok, n = score_strict(items, recs)
        eq, _ = score_dim_eq(items, recs)
        rmap = rates(items, recs)
        fmt_ids = [q for q in recs if items[q].get("struct")]
        fmt_ok = sum(1 for q in fmt_ids
                     if judge_format(items[q], recs[q].get("text") or "",
                                     recs[q].get("stop_why") or "eos")["ok"])
        row = {
            "arm": arm, "size": size, "note": note,
            "n": len(items),
            "strict": round(ok / n * 100, 1), "strict_n": f"{ok}/{n}",
            "dimeq": round(eq, 1),
            "fmt": round(fmt_ok / len(fmt_ids) * 100, 1) if fmt_ids else 0.0,
            "fmt_n": f"{fmt_ok}/{len(fmt_ids)}",
            "dims": {d: {"ok": rmap.get(d, (0, 0))[0], "n": rmap.get(d, (0, 0))[1],
                         "pct": round(rmap[d][0] / rmap[d][1] * 100, 1) if rmap.get(d, (0, 0))[1] else 0.0}
                     for d in dims},
        }
        rows = [r for r in rows if r["arm"] != arm] + [row]
        print(f"  → 维度等权 {row['dimeq']}% · 逐题 {row['strict']}%")

    rows.sort(key=lambda r: -r["dimeq"])
    sec["rows"] = rows
    board["midterm"] = sec
    bp.write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {bp} · 期中 {len(rows)} 行")
    for i, r in enumerate(rows[:8], 1):
        print(f"  {i}. {r['arm']:<24}{r['dimeq']:>6}%  {r['strict']:>5}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
