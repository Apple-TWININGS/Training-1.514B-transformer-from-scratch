# -*- coding: utf-8 -*-
"""重算统一卷排名，专门查"综合排名看着不对"的三件事：

    ① **覆盖面**：有些老臂只跑过期末（无 creative 题），维度数比别人少 ⇒ 维度等权会被抬高；
    ② **维度缺失**：某维 0 题时，`mean` 会不会把它跳过（跳过=分数虚高）；
    ③ **同名维不同题量**：knowledge 69 / safety 61 / code 33 … 等权是否合理。

输出：完整覆盖（≥95%）的「可比榜」+ 全量榜，并列出被剔掉的臂及其原因。
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
sys.path.insert(0, str(R))
from research.bench_judge import judge_item, report_dims, score_dim_eq, score_strict  # noqa: E402

items = {it["uid"]: it for it in json.loads((R / "docs/bench/bench_unified.json").read_text(encoding="utf-8"))}
by_src_qid = {(it["src"], it["id"]): it for it in items.values()}

#: 与 _board_unified 相同的读法：每臂 mid/fin 两份 + 多模型文件里合并
cand = sorted(p.name for p in G.glob("*.jsonl") if p.name.startswith(
    ("_bench_", "_final_", "_l9_bench_", "_l9_final_")))
files: dict[str, dict[str, pathlib.Path]] = collections.defaultdict(dict)
for name in cand:
    for prefix, kind in (("_l9_bench_", "mid"), ("_l9_final_", "fin"),
                         ("_bench_", "mid"), ("_final_", "fin")):
        if name.startswith(prefix):
            files[name[len(prefix):-len(".jsonl")]][kind] = G / name
            break

recs_by_arm: dict[str, dict[int, dict]] = {}
for arm, ks in files.items():
    rec = {}
    for kind, src in (("mid", "midterm"), ("fin", "final")):
        p = ks.get(kind)
        if not p or not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                it = by_src_qid.get((src, d["qid"]))
                if it is not None:
                    rec.setdefault(it["uid"], d)
    recs_by_arm[arm] = rec

dims = report_dims()
print(f"统一卷 {len(items)} 题 · {len(dims)} 维")
print(f"{'臂':<14}{'覆盖':>7}{'维度数':>7}{'维度等权':>10}{'逐题':>10}")
rows = []
for arm, rec in sorted(recs_by_arm.items()):
    if not rec:
        continue
    d_cov = collections.Counter(items[u]["dim"] for u in rec)
    eq, _ = score_dim_eq({u: r for u, r in rec.items()}, rec) if False else (None, None)
    #: 自己算：只对"有题的维度"取平均（这才是 score_dim_eq 的行为）
    ok_by_dim, n_by_dim = collections.Counter(), collections.Counter()
    for u, r in rec.items():
        d = items[u]["dim"]
        n_by_dim[d] += 1
        if judge_item(items[u], r.get("text") or "", r.get("stop_why") or "eos")["ok"]:
            ok_by_dim[d] += 1
    dimeq = sum(ok_by_dim[d] / n_by_dim[d] for d in n_by_dim) / len(n_by_dim) * 100
    okt = sum(ok_by_dim.values())
    rows.append({"arm": arm, "cover": len(rec), "ndim": len(n_by_dim),
                 "dimeq": dimeq, "strict": okt / len(rec) * 100})
    if len(rec) >= len(items) * 0.95:
        print(f"{arm:<14}{len(rec):>7}{len(n_by_dim):>7}{dimeq:>9.1f}%{okt/len(rec)*100:>9.1f}%")

full = [r for r in rows if r["cover"] >= len(items) * 0.95]
partial = [r for r in rows if r["cover"] < len(items) * 0.95]
print(f"\n完整覆盖（≥95%）{len(full)} 个臂 · 覆盖不足 {len(partial)} 个臂")
print("\n=== 覆盖不足的臂（维度数少 ⇒ 维度等权会被抬高）===")
for r in sorted(partial, key=lambda x: -x["dimeq"])[:12]:
    print(f"  {r['arm']:<14} 覆盖 {r['cover']:>3}/{len(items)} · 只有 {r['ndim']} 维 · "
          f"dimeq {r['dimeq']:>5.1f}%")
