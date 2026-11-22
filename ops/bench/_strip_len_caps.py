# -*- coding: utf-8 -*-
"""610 去 max_tok / 去 len_max（2026-11-21）

用户要求：610 不再限制回答长度（模型可以自由展开）；
同时 SFT 要教会模型 4–5 句起步、6–8 句最佳。

改动：
  · 删除每题 max_tok
  · check.len_max → 删除（保留 len_min）
  · 写回 *_nolen.json，并生成一份说明
原卷不动，便于复现旧分数。
"""
import json
import pathlib

SRC = {
    "bench300-v3": pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\docs\bench\bench300-v3.json"),
    "tool_125": pathlib.Path(r"D:\from-laptop\_bench_tool_125.json"),
    "supp_200": pathlib.Path(r"D:\from-laptop\_bench_supp_200.json"),
    "trick_20": pathlib.Path(r"D:\from-laptop\_bench_trick_20.json"),
}
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\docs\bench\nolen")
OUT.mkdir(parents=True, exist_ok=True)

report = []
for name, p in SRC.items():
    if not p.exists():
        print("缺", p)
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = d if isinstance(d, list) else (d.get("items") or [])
    n_mt = n_lm = 0
    for r in rows:
        if "max_tok" in r:
            r.pop("max_tok")
            n_mt += 1
        ck = r.get("check")
        if isinstance(ck, dict):
            if "len_max" in ck:
                ck.pop("len_max")
                n_lm += 1
            if "len_min" not in ck:
                ck["len_min"] = 20      # 防止只答一个字
    out = OUT / f"{name}_nolen.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    report.append((name, len(rows), n_mt, n_lm))
    print(f"{name}: {len(rows)} 题 · 去 max_tok {n_mt} · 去 len_max {n_lm} → {out.name}")

(OUT / "README.md").write_text(
    "# 610 · 不限长版（2026-11-21）\n\n"
    "用户要求：模型可以自由展开回答，评测不再用 max_tok / len_max 压制长度。\n\n"
    "| 卷 | 题数 | 去 max_tok | 去 len_max |\n|---|---:|---:|---:|\n"
    + "\n".join(f"| {n} | {t} | {a} | {b} |" for n, t, a, b in report)
    + "\n\n> 原卷保留在 `docs/bench/` 与 `/root/autodl-tmp/bench/`，旧分数仍可复现。\n"
      "> 新版只保留 `len_min=20`，防止「一个字答案」骗过判据。\n",
    encoding="utf-8")
print("说明已写", OUT / "README.md")
