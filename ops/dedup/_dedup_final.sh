#!/bin/bash
# ① 把 5 个重复 bin **移到隔离目录**（不删）② 重跑建库，闸应通过 ③ 校验 manifest 带戳
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python
LOG=$T/_dedup_final.log
QUAR=$T/corpus-clean/_quarantine

say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

DUP="java_plus3 cpp_plus3 en_plus qa2 math_owm"

echo "════ ① 移到隔离目录（**移动，不删除**）════" | tee -a "$LOG"
mkdir -p "$QUAR"
moved=0
for n in $DUP; do
  f=$T/corpus-clean/$n.bin
  if [ -f "$f" ]; then
    sz=$(( $(stat -c %s "$f") / 2000000 ))
    mv -f "$f" "$QUAR/"
    say "  → 隔离 $n (${sz}M token)"
    moved=$((moved + 1))
  else
    say "  ⏭ $n 已不在"
  fi
done
say "  共移动 $moved 个 → $QUAR"
say "  （想撤销：mv $QUAR/*.bin $T/corpus-clean/ 并删掉 _dup_dropped.json 里对应项）"

echo
echo "════ ② 重跑建库（闸应通过）════" | tee -a "$LOG"
rm -rf $T/corpus-v5
cd $T
$PY -u $T/_build_corpus.py --src $T/corpus-clean --extra $T/corpus-smoke \
    --out $T/corpus-v5 --docs 250 2>&1 | tail -26 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
say "  → exit code = $RC"
if [ "$RC" -ne 0 ]; then
  say "  ❌ 闸仍没过（exit $RC），停。看上面的重复对。"
  exit 1
fi

echo
echo "════ ③ 校验 manifest 带 dedup_checked 戳 ════" | tee -a "$LOG"
$PY - <<'PY' | tee -a "$LOG"
import json, pathlib
p = pathlib.Path("/root/autodl-tmp/corpus-v5/manifest.json")
m = json.loads(p.read_text(encoding="utf-8"))
print(f"  dedup_checked = {m.get('dedup_checked')}")
print(f"  profile 数    = {len(m['profiles'])}")
print(f"  总 token      = {m['total_train_tokens']/1e9:.3f}B")
pairs = m.get("dedup_pairs_over_5pct") or []
print(f"  超 5% 的对    = {len(pairs)} 对")
for x in pairs:
    print(f"    {x['a']} ↔ {x['b']}  {x['dup']*100:.1f}%")
assert m.get("dedup_checked") is True, "**没有 dedup_checked 戳**"
assert not [x for x in pairs if x["dup"] > 0.10], "**还有超 10% 的对**"
print("\n  ✅ manifest 带戳，且没有任何 >10% 的重复对")
PY

echo
echo "════ ④ 最终状态 ════" | tee -a "$LOG"
df -h $T | tail -1 | tee -a "$LOG"
say "隔离区: $(du -sh $QUAR 2>/dev/null | awk '{print $1}')  （$QUAR）"
say "新语料: corpus-v5"
