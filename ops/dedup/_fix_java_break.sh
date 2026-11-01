#!/bin/bash
# 修复 v13 的 java_residual 断链，改用 v8 的 142.4M 版本（比丢失的 v9 16.4M 版更符合「捞回独家」的初衷）
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python
V13=$T/corpus-v13

echo "════ ① 修复 v13/java_residual ════"
SRC=$T/corpus-v8/java_residual/java_residual.bin
if [ ! -e "$SRC" ]; then
  echo "  ✗ v8 的也不在，中止"; exit 1
fi
rm -f $V13/java_residual/*.bin
ln -sfn "$(readlink -f "$SRC")" $V13/java_residual/java_residual.bin
echo "  → $(readlink $V13/java_residual/java_residual.bin)"
echo "  token = $(( $(stat -c %s "$SRC") / 2 ))"

#: 同时修 v10-t050 / v11 / v12 里的断链（它们的 bin 都不在，只改软链不复制）
echo
echo "════ ② 顺带修 v10-t050 / v11 / v12 的断链 ════"
for v in v10-t050 v11 v12; do
  d=$T/corpus-$v/java_residual
  if [ -d "$d" ]; then
    for f in "$d"/*.bin; do
      [ -e "$f" ] && continue
      rm -f "$f"
      ln -sfn "$(readlink -f "$SRC")" "$f"
      echo "  ✓ corpus-$v 修好"
    done
  fi
done

echo
echo "════ ③ 重建 v13 manifest 的 token 数 ════"
$PY - <<'PY'
import json, pathlib
T = pathlib.Path("/root/autodl-tmp")
OUT = T / "corpus-v13"
p = OUT / "manifest.json"
m = json.loads(p.read_text(encoding="utf-8"))

#: 从实际字节重算所有 profile 的 token
tot = 0
dangling = missing = 0
for name in list(m["profiles"]):
    d = OUT / name
    links = list(d.glob("*.bin"))
    act = 0
    ok = True
    for x in links:
        if x.exists():
            act += x.stat().st_size
        else:
            dangling += 1
            ok = False
    if not links:
        missing += 1
        ok = False
    act //= 2
    if ok:
        m["profiles"][name]["train_tokens"] = act
        m["profiles"][name]["shards"] = [
            {"file": x.name, "tokens": x.stat().st_size // 2}
            for x in links if x.exists()]
        tot += act
    else:
        print(f"  ⚠️ {name}: 断链或缺失，从清单移除")
        m["profiles"].pop(name)

m["total_train_tokens"] = tot
m["total_bytes"] = tot * 2
m["note"] = (m.get("note", "") +
             " 2026-10-25 修复：java_residual 原指向已被删除的 corpus-v9，"
             "改用 corpus-v8 的 142.4M 版本（比 v9 的 16.4M 更符合「捞回独家」初衷）。")
p.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"  → {len(m['profiles'])} profile · {tot/1e9:.4f}B token")
print(f"  悬空软链 {dangling} · 缺失 {missing}")
PY

echo
echo "════ ④ 最终验收 ════"
$PY - <<'PY'
import json, pathlib
T = pathlib.Path("/root/autodl-tmp")
m = json.loads((T / "corpus-v13" / "manifest.json").read_text(encoding="utf-8"))
bad = dangling = zero = 0
tot = 0
for name, info in m["profiles"].items():
    d = T / "corpus-v13" / name
    links = list(d.glob("*.bin"))
    act = 0
    for x in links:
        if x.exists():
            act += x.stat().st_size
        else:
            dangling += 1
    act //= 2
    tot += act
    if act == 0: zero += 1
    elif abs(act - info["train_tokens"]) > max(1000, act*0.001): bad += 1
print(f"  账目：记 {m['total_train_tokens']/1e9:.4f}B · 实 {tot/1e9:.4f}B · "
      f"{'✅' if abs(tot-m['total_train_tokens']) < tot*0.001 else '❌'}")
print(f"  空 profile {zero} · 账目不符 {bad} · 悬空软链 {dangling}")
print(f"  java_residual = {m['profiles'].get('java_residual',{}).get('train_tokens',0)/1e6:.1f}M token")
PY

df -h $T | tail -1
