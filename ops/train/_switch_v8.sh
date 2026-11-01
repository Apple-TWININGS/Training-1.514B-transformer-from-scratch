#!/bin/bash
# 把 corpus-current 指向 v8，并验证 manifest 不再有 dedup_checked
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python

ln -sfn $T/corpus-v8 $T/corpus-current
echo "corpus-current → $(readlink $T/corpus-current)"
echo

$PY - <<'PY'
import json, pathlib
T = pathlib.Path("/root/autodl-tmp")
m = json.loads((T / "corpus-v8" / "manifest.json").read_text(encoding="utf-8"))
print("=== corpus-v8 manifest 关键字段 ===")
for k in ("dedup_checked", "dedup_method", "dedup_report",
          "dedup_removed_tokens", "dedup_residual_rate"):
    v = m.get(k, "（无）")
    print(f"  {k:22s} = {v}")
print(f"  {'profile 数':22s} = {len(m['profiles'])}")
print(f"  {'总 token':22s} = {m['total_train_tokens']/1e9:.4f}B")

#: 确认 dedup_checked 真的没了
assert "dedup_checked" not in m, "❌ dedup_checked 还在！"
print("\n  ✅ dedup_checked 已移除（不再给布尔保证）")

#: 账目核对
bad = tot = empty = 0
for name, info in m["profiles"].items():
    d = T / "corpus-v8" / name
    act = sum(b.stat().st_size for b in d.glob("*.bin") if b.exists()) // 2
    tot += act
    if act == 0:
        empty += 1
    elif abs(act - info["train_tokens"]) > max(1000, act * 0.001):
        bad += 1
        print(f"  ❌ {name}: 记 {info['train_tokens']:,} 实 {act:,}")
print(f"\n  账目：记 {m['total_train_tokens']/1e9:.4f}B · 实 {tot/1e9:.4f}B · "
      f"{'✅' if abs(tot-m['total_train_tokens']) < tot*0.001 else '❌'}")
print(f"  空 profile {empty} · 账目不符 {bad}")

#: 移除的 5 条
print("\n  移除明细：")
for p in m.get("dedup_pairs_removed") or []:
    print(f"    {p}")
PY

echo
df -h $T | tail -1
