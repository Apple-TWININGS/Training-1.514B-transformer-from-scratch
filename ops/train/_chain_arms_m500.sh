#!/bin/bash
# 051：等 M500.latest.pt 传完 → 用它做 5 个臂的 SFT（用户 2026-10-31 指定：M500 = 97h 预训练、没做过 SFT）
set -u
PY=/root/miniconda3/bin/python
LOG=/root/autodl-tmp/train_arms_M500.log
BASE=/root/autodl-tmp/M500/M500.latest.pt
: > "$LOG"
cd /root/repo || exit 1
export PYTHONPATH=/root/repo

echo "[$(date +%H:%M:%S)] 等 M500.latest.pt 传完..." >> "$LOG"
prev=0
for i in $(seq 1 360); do
  sz=$(stat -c %s "$BASE" 2>/dev/null || echo 0)
  if [ "$sz" -gt 1000000000 ] && [ "$sz" = "$prev" ]; then break; fi
  prev=$sz
  sleep 20
done
echo "[$(date +%H:%M:%S)] M500 大小 $prev 字节" >> "$LOG"

for arm in 1 2 3 4 5; do
  echo "[$(date +%H:%M:%S)] ==== arm$arm 开始 ====" >> "$LOG"
  $PY -u /root/repo/ops/train/_sft_from_ckpt_051.py \
    --init "$BASE" \
    --sft /root/autodl-tmp/data/arms/arm$arm.json \
    --out /root/autodl-tmp/ckpt_arms/M500_arm$arm.pt \
    --steps 800 --batch 8 --seq 512 --lr 8e-6 --warmup 100 --log-every 100 >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] ==== arm$arm 退出码 $? ====" >> "$LOG"
done
echo "[$(date +%H:%M:%S)] M500 的 5 臂全部结束" >> "$LOG"
