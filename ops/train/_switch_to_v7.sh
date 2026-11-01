#!/bin/bash
# ① 建 `corpus-current` 软链指向 v7（训练一律用这个，避免版本歧义）
# ② 验收 v7 账目
# ③ 报告
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python

echo "════ ① 建 corpus-current → corpus-v7 ════"
ln -sfn $T/corpus-v7 $T/corpus-current
ls -la $T/corpus-current | sed 's/^/  /'
echo "  ⇒ 以后训练用 --corp /root/autodl-tmp/corpus-current"

echo
echo "════ ② corpus-v7 验收 ════"
$PY - <<'PY'
import json, pathlib
T = pathlib.Path("/root/autodl-tmp")
m = json.loads((T / "corpus-v7" / "manifest.json").read_text(encoding="utf-8"))
print(f"  dedup_checked   = {m.get('dedup_checked')}")
print(f"  gate_version    = {m.get('dedup_gate_version')}")
print(f"  checks          = {m.get('dedup_checks')}")
print(f"  selftest        = {m.get('dedup_selftest')}")
print(f"  profile 数      = {len(m['profiles'])}")
print(f"  总 token        = {m['total_train_tokens']/1e9:.4f}B")

bad = empty = dangling = 0
tot = 0
for name, info in m["profiles"].items():
    d = T / "corpus-v7" / name
    links = list(d.glob("*.bin"))
    act = sum(x.stat().st_size for x in links if x.exists()) // 2
    tot += act
    for x in links:
        if not x.exists():
            dangling += 1
    if act == 0:
        print(f"  ⚠️ {name} 是 0 token")
        empty += 1
    elif abs(act - info["train_tokens"]) > max(1000, act * 0.001):
        print(f"  ❌ {name}: 记 {info['train_tokens']:,} 实 {act:,}")
        bad += 1
print(f"\n  账目：记 {m['total_train_tokens']/1e9:.4f}B · 实 {tot/1e9:.4f}B · "
      f"{'✅' if abs(tot-m['total_train_tokens']) < tot*0.001 else '❌'}")
print(f"  空 profile {empty} · 账目不符 {bad} · 悬空软链 {dangling}")

#: 最大的 8 个 profile
print("\n  最大的 8 个 profile：")
for n, i in sorted(m["profiles"].items(), key=lambda kv: -kv[1]["train_tokens"])[:8]:
    print(f"    {n:16s} {i['train_tokens']/1e9:6.3f}B")

#: 与 v6 对比
v6 = json.loads((T / "corpus-v6" / "manifest.json").read_text(encoding="utf-8"))
print(f"\n  v6 {v6['total_train_tokens']/1e9:.4f}B / {len(v6['profiles'])} profile"
      f" → v7 {m['total_train_tokens']/1e9:.4f}B / {len(m['profiles'])} profile")
add = sorted(set(m["profiles"]) - set(v6["profiles"]))
rm = sorted(set(v6["profiles"]) - set(m["profiles"]))
print(f"  新增: {add}")
print(f"  移除: {rm}")
PY

echo
echo "════ ③ 磁盘 ════"
df -h $T | tail -1 | sed 's/^/  /'
du -sh $T/corpus-clean/_quarantine $T/_gate_baseline 2>/dev/null | sed 's/^/  /'
