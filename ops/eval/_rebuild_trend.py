# -*- coding: utf-8 -*-
"""重建 trend.csv：加 profile 列（从 _replay_map.json 反查每个测量点当时在读哪个 profile）。

为什么必须加：复读指标与「当前读的 profile」强耦合，单点可摆动 ±0.25。
只有同一 profile 的点之间才能比较趋势。
"""
import csv
import json
import pathlib
from collections import defaultdict

DIR = pathlib.Path("<HOME>/monitor/rep")
REPLAY = pathlib.Path("<HOME>/_replay_map.json")
TOTAL = 1_261_393
COLS = ["step", "progress", "profile", "distinct3_greedy", "distinct3_all",
        "rep_span_pct", "max_repeat_run_median", "max_repeat_run_p90",
        "zlib_ratio", "eos_early_pct", "cross_sample_overlap", "mean_tokens"]

pmap, tgt = {}, 0
if REPLAY.is_file():
    d = json.loads(REPLAY.read_text(encoding="utf-8"))
    pmap = {s: p for s, p, _ in d["per_step"]}
    tgt = d["target"]

rows = []
for f in sorted(DIR.glob("pct_*.json"),
                key=lambda x: int(json.loads(x.read_text(encoding="utf-8"))["step"])):
    d = json.loads(f.read_text(encoding="utf-8"))
    s = d["summary"]
    st = d["step"]
    rows.append([st, "%.4f" % (st / TOTAL), pmap.get(st, "?"),
                 "%.4f" % (s.get("distinct3") or 0),
                 "%.4f" % (s.get("distinct3_all") or 0),
                 "%.4f" % s["rep_span_pct"],
                 "%.1f" % s["max_repeat_run_median"],
                 "%.1f" % s["max_repeat_run_p90"],
                 "%.4f" % s["zlib_ratio"],
                 "%.4f" % s["eos_early_pct"],
                 "%.4f" % (s.get("cross_sample_overlap") or 0),
                 "%.1f" % s["mean_tokens"]])

if not rows:
    raise SystemExit("没有 pct_*.json")

p = DIR / "trend.csv"
if p.is_file():
    p.replace(DIR / "trend.csv.bak")
with p.open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(COLS)
    w.writerows(rows)

print("重放覆盖到 step %d；重建 trend.csv %d 行（旧文件 -> trend.csv.bak）" % (tgt, len(rows)))
print(p.read_text(encoding="utf-8"))

print("=== 同一 profile 内的对比（唯一可比的口径）===")
g = defaultdict(list)
for r in rows:
    g[r[2]].append(r)
for prof, rs in g.items():
    if len(rs) < 2:
        print("  %-16s %d 个点（不足以比）" % (prof, len(rs)))
        continue
    print("  %-16s %d 个点" % (prof, len(rs)))
    for r in rs:
        print("     step %6s  greedy %s  all %s  p90 %s"
              % (r[0], r[3], r[4], r[7]))
