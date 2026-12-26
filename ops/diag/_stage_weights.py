# -*- coding: utf-8 -*-
"""把实测可用量写成「待生效」的权重表 + 一份差异清单。

不直接覆盖 v21_profiles_v3.json —— 因为 pw 只在训练启动时读一次，
覆盖了也会在**下一次意外重启**时静默改变配比。留成显式的两步：
  mv <HOME>/v21/v21_profiles_v3.json        <HOME>/v21/v21_profiles_v3.old.json
  mv <HOME>/v21/v21_profiles_v3_MEASURED.json <HOME>/v21/v21_profiles_v3.json
"""
import json
import pathlib

TBL = pathlib.Path("<HOME>/_mask_table.json")
CUR = pathlib.Path("<HOME>/v21/v21_profiles_v3.json")
OUT = pathlib.Path("<HOME>/v21/v21_profiles_v3_MEASURED.json")
DOC = pathlib.Path("<HOME>/_profiles_v3_measured_20261106.json")

scan = json.loads(TBL.read_text(encoding="utf-8"))["profiles"]
cur = json.loads(CUR.read_text(encoding="utf-8"))

new = {}
diff = []
for p, v in cur.items():
    mt_old = float(v.get("masked_tokens") or v.get("kept_tokens") or 0)
    r = scan.get(p)
    mt_new = float(r["kept_tokens"]) if r and r.get("shards") else mt_old
    item = dict(v)
    item["masked_tokens"] = int(mt_new)
    item["masked_tokens_source"] = "measured_20261106"
    new[p] = item
    if abs(mt_new - mt_old) > max(1e6, 0.01 * max(mt_old, 1)):
        diff.append((p, mt_old, mt_new, mt_new / mt_old if mt_old else float("inf")))

OUT.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
DOC.write_text(json.dumps({"generated": "2026-11-06",
                           "method": "ops/monitor/mask_table.py（已扣亚 64 token 的篇）",
                           "profiles": new}, ensure_ascii=False, indent=1),
               encoding="utf-8")

print("待生效表 → %s（%d 条）" % (OUT, len(new)))
print("\n=== 与现行表差异（差 > max(1M, 1%%)）%d 条 ===" % len(diff))
print("  %-18s %12s %12s %8s" % ("profile", "现行", "实测", "倍数"))
for p, a, b, k in sorted(diff, key=lambda x: -abs(x[2] - x[1])):
    print("  %-18s %10.1fM %10.1fM %8.2f" % (p, a / 1e6, b / 1e6, k))

print("\n=== 生效后的影响（桶级，按新表重算份额）===")
import ast
SRC = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")
BUCKETS = None
for n in ast.parse(SRC.read_text(encoding="utf-8")).body:
    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
        BUCKETS = ast.literal_eval(n.value)
        break
q = json.loads(pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json")
               .read_text(encoding="utf-8"))["by_bucket"]
for b in ("math", "cot_math", "zh_web", "books_zh", "wiki", "novel"):
    ps = BUCKETS.get(b, [])
    print("  [%s] 配额 %.1fM" % (b, q[b] / 1e6))
    for tag, tab in (("现行", cur), ("实测", new)):
        pw = {p: float((tab.get(p) or {}).get("masked_tokens") or 0) for p in ps}
        s = sum(pw.values()) or 1
        eps = []
        for p in ps:
            share = q[b] * pw[p] / s
            av = float((scan.get(p) or {}).get("kept_tokens") or 0)
            if av:
                eps.append((share / av, p))
        eps.sort(reverse=True)
        print("    %s：最高 %s = %.2f 轮" %
              (tag, eps[0][1] if eps else "-", eps[0][0] if eps else 0))
