#!/bin/bash
# 051：用 M500L.best（不是 latest）做 8000 步的 5 臂；best 由用户 Jupyter 或本机上传到任一位置
set -u
PY=/root/miniconda3/bin/python
LOG=/root/autodl-tmp/train_long_best.log
: > "$LOG"
cd /root/repo || exit 1
export PYTHONPATH=/root/repo

echo "[$(date +%H:%M:%S)] 等 M500L.best.pt ..." >> "$LOG"
BASE=""
prev=0
for i in $(seq 1 500); do
  for cand in /root/autodl-tmp/M500L/M500L.best.pt /root/autodl-tmp/ckpt_base/M500L_best.pt; do
    sz=$(stat -c %s "$cand" 2>/dev/null || echo 0)
    if [ "$sz" -gt 900000000 ] && [ "$sz" = "$prev" ]; then BASE="$cand"; break 2; fi
  done
  prev=$(stat -c %s /root/autodl-tmp/M500L/M500L.best.pt 2>/dev/null || stat -c %s /root/autodl-tmp/ckpt_base/M500L_best.pt 2>/dev/null || echo 0)
  sleep 20
done
echo "[$(date +%H:%M:%S)] 基座 = $BASE（大小 $(stat -c %s "$BASE" 2>/dev/null)）" >> "$LOG"
[ -z "$BASE" ] && { echo "没等到 best，退出" >> "$LOG"; exit 1; }

for arm in 1 2 3 4 5; do
  [ -f /root/autodl-tmp/ckpt_arms/best_arm$arm.pt ] && { echo "[$(date +%H:%M:%S)] best_arm$arm 已存在，跳过" >> "$LOG"; continue; }
  echo "[$(date +%H:%M:%S)] ==== best_arm$arm 开始（8000 步）====" >> "$LOG"
  $PY -u /root/repo/ops/train/_sft_from_ckpt_051.py \
    --init "$BASE" \
    --sft /root/autodl-tmp/data/arms/arm$arm.json \
    --out /root/autodl-tmp/ckpt_arms/best_arm$arm.pt \
    --steps 8000 --batch 8 --seq 512 --lr 8e-6 --warmup 200 --log-every 500 >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] ==== best_arm$arm 退出码 $? ====" >> "$LOG"
done
echo "[$(date +%H:%M:%S)] best 5 臂结束" >> "$LOG"
