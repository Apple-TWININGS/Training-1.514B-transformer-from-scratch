#!/bin/bash
# B 方案：停 b1b 的 10B 训练 → 在 b1b 上**并行过滤**它自己的 corpus-65k（数据本地，不用传）
#
# 为什么在 b1b 上过滤：
#   · 数据就在本地（47 GB），零传输
#   · 磁盘 62 GB 空闲（够 17 GB 输出 + 峰值）
#   · 停训后 CPU 全空出来
#
# 并行策略：先跑小 profile（净腾空间），再跑大的。
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python
LOG=$T/_filter_b1b.log

say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

echo "════ ① 停 10B 训练 ════"
K1="continue_train"; K2="_ddp"
PIDS=$(ps -eo pid,args | grep "${K1}${K2}" | grep -v grep | grep -v "$$" | awk '{print $1}')
if [ -n "$PIDS" ]; then
  echo "  停 $PIDS"
  kill $PIDS 2>/dev/null || true
  sleep 6
  LEFT=$(ps -eo pid,args | grep "${K1}${K2}" | grep -v grep | grep -v "$$" | awk '{print $1}')
  [ -n "$LEFT" ] && kill -9 $LEFT 2>/dev/null || true
fi
sleep 2
echo -n "  剩余训练进程: "
ps -eo args | grep "${K1}${K2}" | grep -v grep | wc -l
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

echo
echo "════ ② 准备过滤脚本 ════"
#: b1b 上没有 _filter_parallel.sh，现写一个：按小→大顺序，控制并发
cat > $T/_filter_b1b.sh <<'EOS'
#!/bin/bash
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python
SRC=$T/corpus-65k
OUT=$T/corpus-clean
LOG=$T/_filter_b1b.log
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

mkdir -p "$OUT"
#: 小 → 大：先净腾空间，避免并发时磁盘紧张
ORDER="go_plus math_plus news novel ic2_news ic2_tech ic2_film ic2_lit en_plus en_plus3 java_plus cpp_plus en code_plus"
#: 同时最多 3 个（每个输出 0.2–4 GB，峰值约 3×4=12 GB + 源 47 GB < 62 GB）
MAXP=3

running=0
for prof in $ORDER; do
  pdir=$SRC/$prof
  [ -d "$pdir" ] || continue
  obin=$OUT/$prof.bin
  if [ -f "$obin" ] && [ "$(stat -c %s "$obin")" -gt 1000000 ]; then
    say "  ⏭ $prof 已有输出，删源"
    rm -rf "$pdir"; continue
  fi
  rm -rf $T/_one_$prof && mkdir -p $T/_one_$prof
  ln -sfn "$pdir" "$T/_one_$prof/$prof"
  cp $SRC/manifest.json $T/_one_$prof/ 2>/dev/null || true
  say "  ▶ 起 $prof（源 $(du -sm $pdir | awk '{print $1}') MB）"
  (
    timeout 14400 $PY -u $T/_audit_by_genre.py --root $T/_one_$prof --mode filter \
      --procs 1 --out $T/_c_$prof >> "$LOG" 2>&1 \
    && b=$(find $T/_c_$prof -name "$prof.bin" | head -1) \
    && [ -n "$b" ] && [ "$(stat -c %s "$b")" -gt 1000000 ] \
    && mv -f "$b" "$obin" \
    && rm -rf "$pdir" $T/_c_$prof $T/_one_$prof \
    && say "  ✓ $prof → $(( $(stat -c %s $obin) / 2000000 ))M token，已删源"
  ) &
  running=$((running + 1))
  if [ $running -ge $MAXP ]; then
    wait -n 2>/dev/null || wait
    running=$((running - 1))
  fi
done
wait
say "════ 全部完成 ════"
du -sh "$OUT" 2>/dev/null
find "$OUT" -name '*.bin' | wc -l
df -h $T | tail -1
EOS
chmod +x $T/_filter_b1b.sh

echo
echo "════ ③ 起过滤（3 并发，小 profile 先行）════"
cd $T
setsid nohup bash $T/_filter_b1b.sh > $T/_fb.out 2>&1 < /dev/null &
sleep 100
tail -14 $LOG 2>/dev/null
echo
df -h $T | tail -1
nproc
