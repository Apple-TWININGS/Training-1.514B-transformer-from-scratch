#!/bin/bash
# v8.4 数据 × 60% 基座（2026-11-22）：去重后的 280k、口语 20%、1.2 epoch（4,870 步）
set -u
LOG=/root/_v84_60p.log
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt1p5/base_60p.pt
DATA=/root/autodl-tmp/sft/v8_4.jsonl
CK=/root/autodl-tmp/ckpt1p5/sft_v84_on60p.pt

exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 启动 v8.4 × 60% 基座"
ls -lh "$BASE" "$DATA"

cd /root/repo
$PY -u ops/train/_sft_from_ckpt_051.py \
  --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps 4870 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 --save-every 0
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 610（老卷：v3+tool+supp）"
$PY ops/eval/_eval610.py --ckpt "$CK" --out /root/autodl-tmp/eval/v84_60p_610.json
echo "[$(date '+%F %T')] 英文150"
$PY ops/eval/_eval_en.py --ckpt "$CK" --out /root/autodl-tmp/eval/v84_60p_en150.json

touch /root/_v84_60p.done
echo "[$(date '+%F %T')] 全部完成"
