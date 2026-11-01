#!/bin/bash
# 安全检查通过后执行删除。只删这三项，全部不在一三依赖链上。
set -u
T=/root/autodl-tmp

#: ══════════ 删除前最后一道断言 ══════════
echo "════ 删除前断言 ════"

#: 1) 这三个目标都不在 v13 的依赖链里
for p in pretrain500/smoke corpus-65k-v2 raw_cpp raw_extra; do
  if [ ! -e "$T/$p" ]; then echo "  ⏭ $p 不存在"; continue; fi
  hit=$(find $T/corpus-v13 -name '*.bin' -exec readlink -f {} \; 2>/dev/null \
        | grep -c "$T/$p" || true)
  if [ "$hit" -gt 0 ]; then
    echo "  ❌ $p 被 corpus-v13 引用（$hit 处）→ **跳过**"
  else
    echo "  ✅ $p 未被引用"
  fi
done

#: 2) models 完全不动
echo
echo "  models（33G）: 不删，只列一遍确认"
du -sh $T/models 2>/dev/null | sed 's/^/    /'

#: 3) v13 当前账目
echo
echo "  删除前 v13 状态："
python3 - <<'PY' 2>/dev/null | sed 's/^/    /'
import json, pathlib
m = json.loads((pathlib.Path("/root/autodl-tmp")/"corpus-v13"/"manifest.json").read_text())
print(f"{len(m['profiles'])} profile · {m['total_train_tokens']/1e9:.4f}B token")
PY

#: ══════════ 执行删除 ══════════
echo
echo "════ 执行删除 ════"
BEFORE=$(df --output=avail $T | tail -1)
for p in pretrain500/smoke corpus-65k-v2 raw_cpp raw_extra; do
  [ -e "$T/$p" ] || continue
  #: 复检一次（防止上一步判断和这一步之间状态变化）
  hit=$(find $T/corpus-v13 -name '*.bin' -exec readlink -f {} \; 2>/dev/null \
        | grep -c "$T/$p" || true)
  if [ "$hit" -gt 0 ]; then echo "  ⏭ 跳过 $p（被引用）"; continue; fi
  sz=$(du -sh "$T/$p" 2>/dev/null | awk '{print $1}')
  rm -rf "$T/$p"
  echo "  ✅ 删 $p ($sz)"
done
AFTER=$(df --output=avail $T | tail -1)
echo "  释放 $(( (AFTER-BEFORE)/1024/1024 )) GB"

#: ══════════ 删除后验证 ══════════
echo
echo "════ 删除后验证 v13 完好 ════"
python3 - <<'PY' 2>/dev/null | sed 's/^/  /'
import json, pathlib
T = pathlib.Path("/root/autodl-tmp")
m = json.loads((T/"corpus-v13"/"manifest.json").read_text())
bad = dangling = tot = 0
for name, info in m["profiles"].items():
    d = T/"corpus-v13"/name
    act = 0
    for x in d.glob("*.bin"):
        if x.exists(): act += x.stat().st_size
        else: dangling += 1
    act //= 2
    tot += act
    if abs(act - info["train_tokens"]) > max(1000, act*0.001):
        bad += 1
print(f"{len(m['profiles'])} profile · 记 {m['total_train_tokens']/1e9:.4f}B · 实 {tot/1e9:.4f}B")
print(f"{'✅ 完好' if abs(tot-m['total_train_tokens']) < tot*0.001 and dangling==0 else '❌ 有问题'} · 账目不符 {bad} · 悬空 {dangling}")
PY

echo
df -h $T | tail -1
echo
echo "════ 剩余大项 ════"
du -sh $T/* 2>/dev/null | sort -rh | head -8 | sed 's|/root/autodl-tmp/||;s/^/  /'
