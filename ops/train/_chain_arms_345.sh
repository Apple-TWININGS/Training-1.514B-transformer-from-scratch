#!/bin/bash
# 051：M500L 基座，接着跑 arm3/4/5（arm1/arm2 已在 03:18 存盘）
set -u
PY=/root/miniconda3/bin/python
LOG=/root/autodl-tmp/train_arms_500m.log
BASE=/root/autodl-tmp/ckpt_base/M500L_base.pt
cd /root/repo || exit 1
export PYTHONPATH=/root/repo

for arm in 3 4 5; do
  [ -f /root/autodl-tmp/ckpt_arms/arm$arm.pt ] && { echo "[$(date +%H:%M:%S)] arm$arm 已存在，跳过" >> "$LOG"; continue; }
  echo "[$(date +%H:%M:%S)] ==== arm$arm 开始 ====" >> "$LOG"
  $PY -u /root/repo/ops/train/_sft_from_ckpt_051.py \
    --init "$BASE" \
    --sft /root/autodl-tmp/data/arms/arm$arm.json \
    --out /root/autodl-tmp/ckpt_arms/arm$arm.pt \
    --steps 800 --batch 8 --seq 512 --lr 8e-6 --warmup 100 --log-every 200 >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] ==== arm$arm 退出码 $? ====" >> "$LOG"
done
echo "[$(date +%H:%M:%S)] arm3-5 结束" >> "$LOG"
