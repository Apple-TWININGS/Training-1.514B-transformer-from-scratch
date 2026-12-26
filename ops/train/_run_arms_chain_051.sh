#!/bin/bash
# 051：等语料传完 → 预训练基座 → 跑 5 个 SFT 臂（链式，后台，日志落文件）
set -u
cd ${HOME}/repo || exit 1
export PYTHONPATH=${HOME}/repo
LOG=${CKPT_DIR}/train_arms.log
: > "$LOG"

echo "[$(date +%H:%M:%S)] 等语料上传完成..." >> "$LOG"
prev=0
for i in $(seq 1 120); do
  sz=$(stat -c %s ${CKPT_DIR}/data/corpus_mix.txt 2>/dev/null || echo 0)
  if [ "$sz" -gt 0 ] && [ "$sz" = "$prev" ]; then break; fi
  prev=$sz
  sleep 15
done
echo "[$(date +%H:%M:%S)] 语料大小 $prev 字节，开始预训练" >> "$LOG"

${HOME}/miniconda3/bin/python -u ${HOME}/repo/ops/train/_train_arms_051.py --stage pretrain \
  --steps 1200 --bs 16 --seq 1024 --lr 6e-4 >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 预训练结束（退出码 $?）" >> "$LOG"

${HOME}/miniconda3/bin/python -u ${HOME}/repo/ops/train/_train_arms_051.py --stage arms \
  --epochs 2 --sft-lr 1e-4 >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 全部结束（退出码 $?）" >> "$LOG"
