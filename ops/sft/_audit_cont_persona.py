"""查 cont_persona 桶：有多少条、答案多长、是否进了 pair_v8 训练集。

这是回答「小说已在 SFT 里，为什么还不会写长文」的关键。
"""
from __future__ import annotations

import json
import pathlib

FINAL6 = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\sft\buckets_final6")
PAIR = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\sft")  # 供参考

p = FINAL6 / "cont_persona.jsonl"
if not p.is_file():
    cands = [f for f in FINAL6.glob("*.jsonl") if "persona" in f.name or "cont" in f.name]
    print("没找到 cont_persona.jsonl，候选：", [c.name for c in cands])
    p = cands[0] if cands else None

if p is None:
    raise SystemExit(1)

rows = [json.loads(l) for l in p.open(encoding="utf-8", errors="replace") if l.strip()]
print(f"=== {p.name} ===")
print(f"  条数 {len(rows):,}")

lens = sorted(len(r.get("answer") or "") for r in rows)
n = len(lens)
print(f"  答案字数: p10 {lens[int(n*0.1)]} · p50 {lens[n//2]} · p90 {lens[int(n*0.9)]} · max {lens[-1]}")
print(f"  平均 {sum(lens)//max(n,1)} 字")
print(f"  超过 300 字的: {sum(1 for x in lens if x > 300):,} 条 "
      f"({sum(1 for x in lens if x > 300)/max(n,1)*100:.1f}%)")
print(f"  超过 800 字的: {sum(1 for x in lens if x > 800):,} 条")

#: prompt 形态
print(f"\n  前 3 条 prompt:")
for r in rows[:3]:
    print(f"    {str(r.get('prompt'))[:150]}")

#: 是否在训练集里（pair_v8_clean 在 002，这里查本地有无）
print(f"\n=== 是否进了 pair_v8 ===")
print("  pair_v8_clean.json 在 002 的 /root/autodl-tmp/sft/，本地无法直接查")
print(f"  但 pair_v8 的构建逻辑是遍历 final6 全部 *.jsonl → cont_persona **应该已包含**")

print(f"\n=== 结论 ===")
if lens[n//2] < 200:
    print(f"  🔴 中位答案只有 {lens[n//2]} 字 → 教的是「短续写」，不是「写长文」")
    print(f"     模型学到：接一两句就停。这解释了为什么它写不长。")
else:
    print(f"  中位 {lens[n//2]} 字，长度不算短；需查是否被 seq 截断（SFT seq=512）")
