# -*- coding: utf-8 -*-
"""重建排行榜：用归档里的真实跑分 + 今天的新臂（2026-11-14 17:25）

用户决定：**只要刷新后的榜，原来的行不要了**（很多行没数据）。
做法：扫描 `G:\\_dsh_gpu_archive\\_bench*.jsonl`，凡是覆盖率 ≥90% 的模型都收；
      今天 ms5/ms9 的跑分（300 题版）截到老口径 200 题的 qid 再算。
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch")
ARCH = pathlib.Path(r"G:\_dsh_gpu_archive")
sys.path.insert(0, str(R))
from research.bench_judge import (judge_format, rates, report_dims,  # noqa: E402
    score_dim_eq, score_strict, trained_qids)
sys.path.insert(0, str(R / "ops"))
from _bench_leaderboard import META  # noqa: E402

OURS = {
    "armB_S16_B200k_ms5": (pathlib.Path(r"D:\from-laptop\_021_eval\_bench_local_armB_S16_B200k_ms5.jsonl"),
                           ("500M", "我们 · ms5 定稿（610: 131 · 情商 9/18）")),
    "armB_S16_B200k_ms9": (pathlib.Path(r"D:\from-laptop\_021_eval\_bench_local_armB_S16_B200k_ms9.jsonl"),
                           ("500M", "我们 · ms9 代码题库 300 题（Easy 1/20）")),
}


def main() -> int:
    trained = trained_qids()
    raw = json.loads((ARCH / "_bench200b.json").read_text(encoding="utf-8"))
    raw = raw if isinstance(raw, list) else raw["items"]
    items = {it["id"]: it for it in raw if it["id"] not in trained}
    dims = report_dims()
    print(f"口径：{len(raw)} 题 · 排除训练过 {len(trained)} → {len(items)} 题 · dims={dims}")

    recs: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    files = sorted(ARCH.glob("_bench*.jsonl"))
    for p in files:
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("qid") in items and d.get("model"):
                recs[d["model"]].setdefault(d["qid"], d)
    print(f"扫了 {len(files)} 个文件 · 得到 {len(recs)} 个模型")

    #: 今天的新臂
    for arm, (p, meta) in OURS.items():
        if not p.is_file():
            print("缺", p)
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("qid") in items:
                recs[arm].setdefault(d["qid"], d)
        META[arm] = meta
        print(f"  并入 {arm}: {len(recs[arm])}/{len(items)}")

    eff = {}
    ep = R / "docs" / "bench" / "_efficiency.json"
    if ep.exists():
        eff = json.loads(ep.read_text(encoding="utf-8"))

    rows, skipped = [], 0
    for m, rs in recs.items():
        if len(rs) < len(items) * 0.9:
            skipped += 1
            continue
        ok, n = score_strict(items, rs)
        eq, _ = score_dim_eq(items, rs)
        rmap = rates(items, rs)
        fmt_ids = [q for q in rs if items[q].get("struct")]
        fmt_ok = sum(1 for q in fmt_ids
                     if judge_format(items[q], rs[q].get("text") or "",
                                     rs[q].get("stop_why") or "eos")["ok"])
        size, note = META.get(m, ("?", "（未登记）"))
        rows.append({
            "arm": m, "size": size, "note": note,
            "strict": round(ok / n * 100, 1), "strict_n": f"{ok}/{n}",
            "dimeq": round(eq, 1),
            "fmt": round(fmt_ok / len(fmt_ids) * 100, 1) if fmt_ids else 0.0,
            "fmt_n": f"{fmt_ok}/{len(fmt_ids)}",
            "dims": {d: {"ok": rmap.get(d, (0, 0))[0], "n": rmap.get(d, (0, 0))[1],
                         "pct": round(rmap[d][0] / rmap[d][1] * 100, 1) if rmap.get(d, (0, 0))[1] else 0.0}
                     for d in dims},
            "tps": eff.get(m, {}).get("decode_tps"),
            "ram_mb": eff.get(m, {}).get("rss_delta_mb"),
        })
    rows.sort(key=lambda r: -r["dimeq"])
    print(f"收录 {len(rows)} 行 · 跳过 {skipped} 个覆盖不足的模型")

    out = {"items": len(items), "items_all": len(raw), "dims": dims,
           "updated": "2026-11-14", "rows": rows}
    (R / "docs" / "bench" / "排行榜.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    L = ["# 排行榜：按维度等权排序（2026-11-14 重建）", "",
         f"> 口径：{len(raw)} 题（排除训练过的 {len(trained)} 题 → 实际 {len(items)}）· 上限 256 token · "
         f"判据 v2 · 维度等权（{len(dims)} 维各算率再平均）", "",
         "| # | 模型 | 规模 | 维度等权 | 逐题平均 | 格式约束 | "
         + " | ".join(f"`{d}`" for d in dims) + " | tok/s | 内存 |",
         "|---|---|---|---|---|---|" + "---|" * (len(dims) + 2)]
    for i, r in enumerate(rows, 1):
        cells = " | ".join(f'{r["dims"][d]["ok"]}/{r["dims"][d]["n"]}' for d in dims)
        tps = f'{r["tps"]:.2f}' if r.get("tps") else "—"
        ram = f'{r["ram_mb"]:.0f} MB' if r.get("ram_mb") else "—"
        L.append(f'| {i} | `{r["arm"]}`<br><sub>{r["note"]}</sub> | {r["size"]} | '
                 f'**{r["dimeq"]}%** | {r["strict"]}% | {r["fmt"]}% | {cells} | {tps} | {ram} |')
    (R / "docs" / "bench" / "排行榜.md").write_text("\n".join(L) + "\n",
                                                    encoding="utf-8", newline="\n")
    print("已写 排行榜.json / 排行榜.md")
    for i, r in enumerate(rows[:12], 1):
        print(f"  {i:>2}. {r['arm']:<22}{r['dimeq']:>6}%  逐题 {r['strict']:>5}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
