# -*- coding: utf-8 -*-
"""把新臂合并进排行榜（用归档的 200 题口径，保证与老行同尺）2026-11-14 17:15

背景：`_bench_leaderboard.py` 是「从 jsonl 重算全榜」，但老 jsonl 在
`G:\\_dsh_gpu_archive`（200 题口径），而仓库里的 bench200.json 已经涨到 300 题。
直接重算会把老臂全丢掉（覆盖率 200/300 < 90% 被过滤）。
所以这里**只算新臂**，再合并进现有 `排行榜.json`，老行一个不动。
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch")
ARCH = pathlib.Path(r"G:\_dsh_gpu_archive")
sys.path.insert(0, str(R))
from research.bench_judge import (check_text, judge_format, rates,  # noqa: E402
    report_dims, score_dim_eq, score_strict, trained_qids)

NEW_ARMS = {
    "armB_S16_B200k_ms5": ("500M", "我们 · ms5 定稿（610: 131 · 情商 9/18）"),
    "armB_S16_B200k_ms9": ("500M", "我们 · ms9 代码题库 300 题（Easy 1/20）"),
}
RUN = {
    "armB_S16_B200k_ms5": pathlib.Path(r"D:\from-laptop\_021_eval\_bench_local_armB_S16_B200k_ms5.jsonl"),
    "armB_S16_B200k_ms9": pathlib.Path(r"D:\from-laptop\_021_eval\_bench_local_armB_S16_B200k_ms9.jsonl"),
}


def main() -> int:
    trained = trained_qids()
    items_all = json.loads((ARCH / "_bench200b.json").read_text(encoding="utf-8"))
    items_all = items_all if isinstance(items_all, list) else items_all["items"]
    items = {it["id"]: it for it in items_all if it["id"] not in trained}
    print(f"口径：{len(items_all)} 题 · 排除训练过 {len(trained)} → 实际 {len(items)} 题")

    board_p = R / "docs" / "bench" / "排行榜.json"
    board = json.loads(board_p.read_text(encoding="utf-8"))
    dims = board.get("dims") or report_dims()
    rows = board.get("rows", [])
    print(f"现有榜：{len(rows)} 行 · dims={dims}")

    for arm, (size, note) in NEW_ARMS.items():
        p = RUN[arm]
        if not p.is_file():
            print("缺跑分文件", p)
            continue
        recs = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["qid"] in items:
                recs.setdefault(d["qid"], d)
        cov = len(recs) / len(items)
        print(f"{arm}: {len(recs)}/{len(items)} 题（覆盖 {cov:.0%}）")
        if cov < 0.9:
            print("  覆盖率不足 90%，跳过（口径不一致）")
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
            "strict": round(ok / n * 100, 1), "strict_n": f"{ok}/{n}",
            "dimeq": round(eq, 1),
            "fmt": round(fmt_ok / len(fmt_ids) * 100, 1) if fmt_ids else 0.0,
            "fmt_n": f"{fmt_ok}/{len(fmt_ids)}",
            "dims": {d: {"ok": rmap.get(d, (0, 0))[0], "n": rmap.get(d, (0, 0))[1],
                         "pct": round(rmap[d][0] / rmap[d][1] * 100, 1) if rmap.get(d, (0, 0))[1] else 0.0}
                     for d in dims},
            "tps": None, "ram_mb": None,
        }
        rows = [r for r in rows if r["arm"] != arm] + [row]
        print(f"  → 维度等权 {row['dimeq']}% · 逐题 {row['strict']}%（{row['strict_n']}）")

    rows.sort(key=lambda r: -r["dimeq"])
    board["rows"] = rows
    board["updated"] = "2026-11-14"
    board_p.write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {board_p} · {len(rows)} 行")

    #: 同步 md
    L = ["# 排行榜：按维度等权排序", "",
         f"> 更新 2026-11-14 · 口径：上限 256 token · 判据 v2 · 维度等权（{len(dims)} 维各算率再平均）", "",
         "| # | 模型 | 规模 | 维度等权 | 逐题平均 | 格式约束 | " + " | ".join(f"`{d}`" for d in dims) + " |",
         "|---|---|---|---|---|---|" + "---|" * len(dims)]
    for i, r in enumerate(rows, 1):
        cells = " | ".join(f'{r["dims"][d]["ok"]}/{r["dims"][d]["n"]}' for d in dims)
        L.append(f'| {i} | `{r["arm"]}`<br><sub>{r.get("note","")}</sub> | {r.get("size","?")} | '
                 f'**{r["dimeq"]}%** | {r["strict"]}% | {r.get("fmt",0)}% | {cells} |')
    (R / "docs" / "bench" / "排行榜.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("已写 排行榜.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
