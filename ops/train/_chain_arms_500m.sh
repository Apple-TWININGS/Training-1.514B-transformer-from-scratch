#!/bin/bash
# 051：用「自己读 arch_cfg」的 SFT 训练器依次跑 5 个臂
set -u
PY=/root/miniconda3/bin/python
LOG=/root/autodl-tmp/train_arms_500m.log
BASE=/root/autodl-tmp/ckpt_base/M500L_base.pt
: > "$LOG"
cd /root/repo || exit 1
export PYTHONPATH=/root/repo

for arm in 1 2 3 4 5; do
  echo "[$(date +%H:%M:%S)] ==== arm$arm 开始 ====" >> "$LOG"
  $PY -u /root/repo/ops/train/_sft_from_ckpt_051.py \
    --init "$BASE" \
    --sft /root/autodl-tmp/data/arms/arm$arm.json \
    --out /root/autodl-tmp/ckpt_arms/arm$arm.pt \
    --steps 800 --batch 8 --seq 512 --lr 8e-6 --warmup 100 --log-every 100 >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] ==== arm$arm 退出码 $? ====" >> "$LOG"
done
echo "[$(date +%H:%M:%S)] 5 臂全部结束" >> "$LOG"
