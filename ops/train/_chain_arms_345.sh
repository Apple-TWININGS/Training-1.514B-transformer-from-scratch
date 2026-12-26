#!/bin/bash
# 051：M500L 基座，接着跑 arm3/4/5（arm1/arm2 已在 03:18 存盘）
set -u
PY=${HOME}/miniconda3/bin/python
LOG=${CKPT_DIR}/train_arms_500m.log
BASE=${CKPT_DIR}/ckpt_base/M500L_base.pt
cd ${HOME}/repo || exit 1
export PYTHONPATH=${HOME}/repo

for arm in 3 4 5; do
  [ -f ${CKPT_DIR}/ckpt_arms/arm$arm.pt ] && { echo "[$(date +%H:%M:%S)] arm$arm 已存在，跳过" >> "$LOG"; continue; }
  echo "[$(date +%H:%M:%S)] ==== arm$arm 开始 ====" >> "$LOG"
  $PY -u ${HOME}/repo/ops/train/_sft_from_ckpt_051.py \
    --init "$BASE" \
    --sft ${CKPT_DIR}/data/arms/arm$arm.json \
    --out ${CKPT_DIR}/ckpt_arms/arm$arm.pt \
    --steps 800 --batch 8 --seq 512 --lr 8e-6 --warmup 100 --log-every 200 >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] ==== arm$arm 退出码 $? ====" >> "$LOG"
done
echo "[$(date +%H:%M:%S)] arm3-5 结束" >> "$LOG"
