"""把 bench_100.json（我写的）标记为 deprecated，并自检 bench_100_v1.json。

为什么废弃我那份
----------------
我的 20 道法规题是按**记忆**写的中国法条（《劳动合同法》第 82 条之类），
**没有可追溯的出处**，条号记错就会让整个评测失去意义。

另一份 `bench_100_v1.json` 的法规题取自 `id_regs` 印尼法规语料，
有 `citation + pasal` 可回溯到原文 —— 按项目规矩「没有出处一律不写」，
我那份不合格。

保留但不废弃的部分：逻辑 40 题里的 16 道原始题已被 v1 继承（L01–L16 完全相同），
所以废弃我这份不会丢东西。
"""
from __future__ import annotations

import collections
import json
import pathlib

BASE = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\bench")
MINE = BASE / "bench_100.json"
THEIRS = BASE / "bench_100_v1.json"

#: ── 1. 标记我那份为 deprecated ──────────────────────────
d = json.loads(MINE.read_text(encoding="utf-8"))
d["_meta"]["deprecated"] = True
d["_meta"]["deprecated_reason"] = (
    "20 道法规题按记忆写中国法条，无 citation/pasal 可追溯，条号可能错；"
    "已被 bench_100_v1.json 取代（其法规题取自 id_regs 语料，可溯源）。"
    "逻辑题的 L01–L16 已被 v1 继承，废弃不丢内容。"
)
d["_meta"]["superseded_by"] = "bench_100_v1.json"
MINE.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"✅ 已标记 {MINE.name} 为 deprecated")

#: ── 2. 自检 bench_100_v1.json ──────────────────────────
v = json.loads(THEIRS.read_text(encoding="utf-8"))
print(f"\n=== 自检 {THEIRS.name} ===")
comp = v.get("_meta", {}).get("composition") or {}
print(f"  _meta.composition: {comp}")

CATS = {
    "logic": {"ref": ("a", "reference", "answer"), "rub": ("rubric",)},
    "regs": {"ref": ("expected", "a", "reference"), "rub": ("rubric",)},
    "contract": {"ref": ("gold",), "rub": ("rubric",)},
    "calc": {"ref": ("answer",), "rub": ("rubric",)},
}
total, problems = 0, []
ids = collections.Counter()
for cat, spec in CATS.items():
    arr = v.get(cat) or []
    total += len(arr)
    n_ref = sum(1 for x in arr if any(x.get(k) for k in spec["ref"]))
    n_rub = sum(1 for x in arr if any(x.get(k) for k in spec["rub"]))
    for x in arr:
        ids[x.get("id")] += 1
    flag = "✅" if n_ref == len(arr) and n_rub == len(arr) else "⚠️"
    print(f"  {flag} {cat:9s} {len(arr):3d} 题 · 有参考 {n_ref:3d} · 有判分 {n_rub:3d}")
    if n_ref != len(arr):
        problems.append(f"{cat} 缺参考答案 {len(arr)-n_ref} 题")
    if n_rub != len(arr):
        problems.append(f"{cat} 缺判分要点 {len(arr)-n_rub} 题")

dup = [k for k, c in ids.items() if c > 1]
print(f"\n  合计 {total} 题 · 重复 ID {dup or '无'}")
if dup:
    problems.append(f"重复 ID: {dup}")

#: 计算题必须有 tolerance，否则无法精确判分
calc_new = v.get("calc") or []
no_tol = [x.get("id") for x in calc_new if "tolerance" not in x]
print(f"  计算题缺 tolerance: {no_tol or '无'}")
if no_tol:
    problems.append(f"计算题缺 tolerance: {no_tol}")

#: 合同题的 gold 必须是数组
bad_gold = [x.get("id") for x in (v.get("contract") or [])
            if not isinstance(x.get("gold"), list)]
print(f"  合同题 gold 非数组: {bad_gold or '无'}")
if bad_gold:
    problems.append(f"合同题 gold 非数组: {bad_gold}")

print(f"\n=== 结论 ===")
if problems:
    print("  ⚠️ 发现问题：")
    for p in problems:
        print("    -", p)
else:
    print("  ✅ 100 题结构完整，可用于评测")

report = BASE / "bench_100_v1_selfcheck.json"
report.write_text(json.dumps({
    "total": total, "composition": comp, "problems": problems,
    "categories_ok": not problems,
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\n→ {report.name}")
