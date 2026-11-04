"""读质量分报告，按 profile 打印 A/C/D 分布（只读，本机跑）。"""
import json
import sys

p = sys.argv[1] if len(sys.argv) > 1 else r"D:\_qscore_web1pct.json"
r = json.load(open(p, encoding="utf-8"))
print(f"docs {r['docs']:,} · tokens_scored {r['tokens_scored']:,} · rate {r['rate']}")
print("全局分档", r["buckets"])
print("分位", {k: round(v, 4) for k, v in r["score_pctl"].items()})
print("估算淘汰 D", f"{r.get('drop_tokens_est_D', 0):,}",
      "· C+D", f"{r.get('drop_tokens_est_CD', 0):,}")
print("直方图", r["hist"])
print()
hdr = "{:<18}{:>8}{:>10}{:>8}{:>8}{:>8}".format("profile", "docs", "tok", "A%", "C%", "D%")
print(hdr)
print("-" * len(hdr))
rows = []
for name, d in r["per_profile"].items():
    b = d.get("buckets", {})
    tot = d.get("docs") or 1
    rows.append((name, d.get("docs", 0), d.get("tok", 0),
                 b.get("A", 0) / tot * 100, b.get("C", 0) / tot * 100,
                 b.get("D", 0) / tot * 100))
for x in sorted(rows, key=lambda z: -z[1]):
    print("{:<18}{:>8,}{:>10,}{:>8.2f}{:>8.2f}{:>8.2f}".format(*x))
