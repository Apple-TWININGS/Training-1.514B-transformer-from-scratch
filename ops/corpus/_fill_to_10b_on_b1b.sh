#!/bin/bash
# 补语料到 10B：过滤剩下的 13 个「有营养」profile（跳过 zh 和 code）
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python
SRC=$T/corpus-65k
OUT=$T/corpus-clean
LOG=$T/_filter_fill.log
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

echo "════ ① 停训练 ════"
K1="continue_train"; K2="_ddp"
P=$(ps -eo pid,args | grep "${K1}${K2}" | grep -v grep | grep -v "$$" | awk '{print $1}')
[ -n "$P" ] && { echo "  停 $P"; kill $P 2>/dev/null; sleep 6; }
L=$(ps -eo pid,args | grep "${K1}${K2}" | grep -v grep | grep -v "$$" | awk '{print $1}')
[ -n "$L" ] && kill -9 $L 2>/dev/null || true
sleep 2
echo -n "  剩余: "; (ps -eo args | grep "${K1}${K2}" | grep -v grep | wc -l)
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

echo
echo "════ ② 补过滤（数学/代码/百科/对话/教科书）════"
#: 跳过 zh（已 54% 偏科）和 code（压缩 JS）
FILL="cosmopedia math_merged math3 math2 mathwp cpp_plus3 java_plus3 jihu_java jihu_cpp jihu_c dialogue qa qa2 wiki_zh wiki2 forum tool med2 med"
MAXP=6
running=0
for prof in $FILL; do
  pdir=$SRC/$prof
  [ -d "$pdir" ] || { say "  跳过 $prof（不存在）"; continue; }
  obin=$OUT/$prof.bin
  if [ -f "$obin" ] && [ "$(stat -c %s "$obin")" -gt 1000000 ]; then
    say "  ⏭ $prof 已有输出"
    continue
  fi
  rm -rf $T/_o_$prof && mkdir -p $T/_o_$prof
  ln -sfn "$pdir" "$T/_o_$prof/$prof"
  cp $SRC/manifest.json $T/_o_$prof/ 2>/dev/null || true
  say "  ▶ 起 $prof（$(du -sm $pdir | awk '{print $1}') MB）"
  (
    timeout 7200 $PY -u $T/_audit_by_genre.py --root $T/_o_$prof --mode filter \
      --procs 1 --out $T/_x_$prof >> "$LOG" 2>&1 \
    && b=$(find $T/_x_$prof -name "$prof.bin" | head -1) \
    && [ -n "$b" ] && [ "$(stat -c %s "$b")" -gt 1000000 ] \
    && mv -f "$b" "$obin" \
    && rm -rf $T/_x_$prof $T/_o_$prof \
    && say "  ✓ $prof → $(( $(stat -c %s $obin) / 2000000 ))M token"
  ) &
  running=$((running + 1))
  if [ $running -ge $MAXP ]; then wait -n 2>/dev/null || wait; running=$((running - 1)); fi
done
wait
say "════ 补过滤完成 ════"

echo
echo "════ ③ 汇总 ════"
$PY - <<'PY'
import pathlib
T = pathlib.Path("/root/autodl-tmp")
tot = 0
rows = []
for f in sorted((T / "corpus-clean").glob("*.bin")):
    n = f.stat().st_size // 2
    tot += n
    rows.append((f.stem, n))
for n, t in sorted(rows, key=lambda x: -x[1]):
    print(f"  {n:16s} {t/1e9:7.3f}B")
print(f"\n  **corpus-clean 合计 {tot/1e9:.3f}B**")
print(f"  + 自有干净中文 3.049B（corpus-smoke）")
print(f"  **总计 {(tot + 3.049e9)/1e9:.3f}B token**")
PY
df -h $T | tail -1
