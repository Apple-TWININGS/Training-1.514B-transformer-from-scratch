#!/bin/bash
# 051：S16 链（修好等待条件）。旧链的 bug：prev 跟的是 best.pt 的大小，永远等不到 S16 到位。
set -u
PY=/root/miniconda3/bin/python
LOG=/root/autodl-tmp/train_long_s16.log
SRC=/root/autodl-tmp/ckpt_base/M500L_S16.pt
cd /root/repo || exit 1
export PYTHONPATH=/root/repo

echo "[$(date +%H:%M:%S)] ==== s16 链启动（修版）====" >> "$LOG"

# 1) 正确等 S16：只比 S16 自己的大小
prev=-1
for i in $(seq 1 600); do
  sz=$(stat -c %s "$SRC" 2>/dev/null || echo 0)
  if [ "$sz" -gt 1900000000 ] && [ "$sz" = "$prev" ]; then
    echo "[$(date +%H:%M:%S)] S16 就绪：$sz 字节" >> "$LOG"
    break
  fi
  prev=$sz
  sleep 15
done

# 2) 等 best 链跑完再开（避免两个 500M 作业抢同一张卡）
while pgrep -f "_chain_best_8000" > /dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] best 链已结束，开始 S16 五臂" >> "$LOG"

for arm in 1 2 3 4 5; do
  [ -f /root/autodl-tmp/ckpt_arms/s16_arm$arm.pt ] && { echo "[$(date +%H:%M:%S)] s16_arm$arm 已存在，跳过" >> "$LOG"; continue; }
  echo "[$(date +%H:%M:%S)] ==== s16_arm$arm 开始（8000 步）====" >> "$LOG"
  $PY -u /root/repo/ops/train/_sft_from_ckpt_051.py \
    --init "$SRC" --sft /root/autodl-tmp/data/arms_gap/arm$arm.json \
    --out /root/autodl-tmp/ckpt_arms/s16_arm$arm.pt \
    --steps 8000 --batch 8 --seq 512 --lr 6e-6 --warmup 200 --log-every 500 >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] ==== s16_arm$arm 退出码 $? ====" >> "$LOG"
  $PY -u /root/repo/ops/train/_chat_probe_051.py \
    --ckpt /root/autodl-tmp/ckpt_arms/s16_arm$arm.pt --max-new 48 --temp 0.8 >> "$LOG" 2>&1
done

# 3) 全部跑完自动跑 300 题
bash /root/repo/ops/eval/_bench_arms_051.sh >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] S16 五臂 + 探针 + 300 题跑分 全部结束" >> "$LOG"
