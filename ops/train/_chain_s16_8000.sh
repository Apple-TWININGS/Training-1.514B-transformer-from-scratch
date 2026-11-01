#!/bin/bash
# 051：S16 到位后，用它做 8000 步的 gap 臂（剔除 S16 已训过的题）
set -u
PY=/root/miniconda3/bin/python
LOG=/root/autodl-tmp/train_long_s16.log
SRC=/root/autodl-tmp/ckpt_base/M500L_S16.pt
: > "$LOG"
cd /root/repo || exit 1
export PYTHONPATH=/root/repo

echo "[$(date +%H:%M:%S)] 等 M500L_S16.pt ..." >> "$LOG"
prev=0
for i in $(seq 1 600); do
  sz=$(stat -c %s "$SRC" 2>/dev/null || echo 0)
  if [ "$sz" -gt 1900000000 ] && [ "$sz" = "$prev" ]; then break; fi
  prev=$sz
  sleep 20
done
echo "[$(date +%H:%M:%S)] S16 大小 $prev 字节" >> "$LOG"

for arm in 1 2 3 4 5; do
  [ -f /root/autodl-tmp/ckpt_arms/s16_arm$arm.pt ] && { echo "[$(date +%H:%M:%S)] s16_arm$arm 已存在，跳过" >> "$LOG"; continue; }
  echo "[$(date +%H:%M:%S)] ==== s16_arm$arm 开始（8000 步）====" >> "$LOG"
  $PY -u /root/repo/ops/train/_sft_from_ckpt_051.py \
    --init "$SRC" \
    --sft /root/autodl-tmp/data/arms_gap/arm$arm.json \
    --out /root/autodl-tmp/ckpt_arms/s16_arm$arm.pt \
    --steps 8000 --batch 8 --seq 512 --lr 6e-6 --warmup 200 --log-every 500 >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] ==== s16_arm$arm 退出码 $? ====" >> "$LOG"
  # 每臂训完立刻探一次，早上直接看结果
  $PY -u /root/repo/ops/train/_chat_probe_051.py \
    --ckpt /root/autodl-tmp/ckpt_arms/s16_arm$arm.pt --max-new 48 --temp 0.8 >> "$LOG" 2>&1
done
echo "[$(date +%H:%M:%S)] S16 五臂 + 探针结束" >> "$LOG"
