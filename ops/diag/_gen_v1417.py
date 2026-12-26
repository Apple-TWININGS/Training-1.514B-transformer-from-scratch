# -*- coding: utf-8 -*-
"""用「正确切片口径」的可采量生成 v14.17 权重表，并预览影响。"""
import ast
import json
import pathlib

OFF = pathlib.Path("<HOME>/_mask_offsets_summary.json")
CUR = pathlib.Path("<HOME>/v21/v21_profiles_v3.json")
OUT = pathlib.Path("<HOME>/v21/v21_profiles_v3.v1417.json")
DOC = pathlib.Path("<HOME>/_profiles_v3_v1417.json")

off = json.loads(OFF.read_text(encoding="utf-8"))
cur = json.loads(CUR.read_text(encoding="utf-8"))
SRC = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")
q = json.loads(pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json").read_text(encoding="utf-8"))["by_bucket"]
BUCKETS = None
for n in ast.parse(SRC.read_text(encoding="utf-8")).body:
    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
        BUCKETS = ast.literal_eval(n.value)
        break

new, diff = {}, []
for p, v in cur.items():
    old = float(v.get("masked_tokens") or v.get("kept_tokens") or 0)
    r = off.get(p)
    nv = float(r["kept_tokens_correct"]) if r and r.get("total_docs") else old
    item = dict(v)
    item["masked_tokens"] = int(nv)
    item["masked_tokens_source"] = "measured_20261106_global_offset"
    new[p] = item
    if abs(nv - old) > max(1e6, 0.01 * max(old, 1)):
        diff.append((p, old, nv))

OUT.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
DOC.write_text(json.dumps({"generated": "2026-11-06", "quota": "v14.17",
                           "method": "ops/monitor/make_mask_offsets.py（全局篇偏移 + 亚64过滤）",
                           "profiles": new}, ensure_ascii=False, indent=1), encoding="utf-8")

print("生成 %s（%d 条）" % (OUT, len(new)))
print("\n=== 与现行表差异 %d 条 ===" % len(diff))
print("  %-18s %12s %12s %8s" % ("profile", "v14.16", "v14.17(实测)", "倍数"))
for p, a, b in sorted(diff, key=lambda x: -abs(x[2] - x[1])):
    print("  %-18s %10.1fM %10.1fM %8.2f" % (p, a / 1e6, b / 1e6, b / a if a else float("inf")))

print("\n=== 生效后的桶内轮数 ===")
print("  %-16s %-28s %-28s" % ("bucket", "v14.16 最高轮数", "v14.17 最高轮数"))
for b in q:
    ps = BUCKETS.get(b, [])
    line = []
    for tag, tab in (("old", cur), ("new", new)):
        pwd = {p: float((tab.get(p) or {}).get("masked_tokens") or 0) for p in ps}
        ssum = sum(pwd.values()) or 1
        eps = []
        for p in ps:
            share = q[b] * pwd[p] / ssum
            av = float((off.get(p) or {}).get("kept_tokens_correct") or 0)
            if av:
                eps.append((share / av, p))
        eps.sort(reverse=True)
        line.append("%.2f (%s)" % (eps[0][0], eps[0][1]) if eps else "-")
    print("  %-16s %-28s %-28s" % (b, line[0], line[1]))

tot_av = sum(v["kept_tokens_correct"] for v in off.values())
print("\n全局：配额 %.1fB / 可采 %.2fB = %.2f 轮"
      % (sum(q.values()) / 1e9, tot_av / 1e9, sum(q.values()) / tot_av))
