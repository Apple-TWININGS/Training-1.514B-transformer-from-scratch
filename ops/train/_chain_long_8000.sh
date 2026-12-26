#!/bin/bash
# 051：长步数 A 线（每臂 8000 步 ≈ 20 分钟），基座 = M500L_base（从没做过 SFT）
set -u
PY=${HOME}/miniconda3/bin/python
LOG=${CKPT_DIR}/train_long_8000.log
BASE=${CKPT_DIR}/ckpt_base/M500L_base.pt
: > "$LOG"
cd ${HOME}/repo || exit 1
export PYTHONPATH=${HOME}/repo
rm -f ${CKPT_DIR}/ckpt_arms/_probe.pt      # 清掉试水产物，省 2 GB

for arm in 1 2 3 4 5; do
  [ -f ${CKPT_DIR}/ckpt_arms/long_arm$arm.pt ] && { echo "[$(date +%H:%M:%S)] long_arm$arm 已存在，跳过" >> "$LOG"; continue; }
  echo "[$(date +%H:%M:%S)] ==== long_arm$arm 开始（8000 步）====" >> "$LOG"
  $PY -u ${HOME}/repo/ops/train/_sft_from_ckpt_051.py \
    --init "$BASE" \
    --sft ${CKPT_DIR}/data/arms/arm$arm.json \
    --out ${CKPT_DIR}/ckpt_arms/long_arm$arm.pt \
    --steps 8000 --batch 8 --seq 512 --lr 8e-6 --warmup 200 --log-every 500 >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] ==== long_arm$arm 退出码 $? ====" >> "$LOG"
done
echo "[$(date +%H:%M:%S)] 长步数 5 臂结束" >> "$LOG"
