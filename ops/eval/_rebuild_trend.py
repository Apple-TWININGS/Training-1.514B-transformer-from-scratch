# -*- coding: utf-8 -*-
"""从已有的 pct_*.json 重建 trend.csv（补上 distinct3_all 列，保留历史）。"""
import csv
import json
import pathlib

DIR = pathlib.Path("/root/monitor/rep")
TOTAL = 1_261_393
COLS = ["step", "progress", "distinct3_greedy", "distinct3_all", "rep_span_pct",
        "max_repeat_run_median", "max_repeat_run_p90", "zlib_ratio",
        "eos_early_pct", "cross_sample_overlap", "mean_tokens"]

files = sorted(DIR.glob("pct_*.json"), key=lambda p: int(json.loads(
    p.read_text(encoding="utf-8"))["step"]))
rows = []
for f in files:
    d = json.loads(f.read_text(encoding="utf-8"))
    s = d["summary"]
    rows.append([d["step"], "%.4f" % (d["step"] / TOTAL),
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
    raise SystemExit("没有 pct_*.json 可重建")
bak = DIR / "trend.csv.bak"
if (DIR / "trend.csv").is_file():
    (DIR / "trend.csv").replace(bak)
with (DIR / "trend.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(COLS)
    w.writerows(rows)
print("重建 trend.csv：%d 行（旧文件备份为 trend.csv.bak）" % len(rows))
print(open(DIR / "trend.csv", encoding="utf-8").read())
