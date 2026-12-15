#!/bin/bash
# 在 051 上训 fact-fix SFT 臂（2026-12-15）
# 用法：bash ops/sft/_run_arm_factfix.sh [clean|style] [init.pt]
#   clean = mix_v7 + fact_fix(40)  （与 SFT224.5k 同配方，只加纠偏数据）
#   style = mix_v8_style（同时降长答/open_chat 权重、提短答）
set -euo pipefail
ARM="${1:-clean}"
INIT="${2:-/root/autodl-tmp/ckpt_a3_224500.pt}"
cd /root/repo
PY=/root/miniconda3/bin/python
MIX7=/root/autodl-tmp/mix_v7.dedup.jsonl
FF=/root/autodl-tmp/fact_fix-20261215.jsonl
COMB=/root/autodl-tmp/mix_v7_factfix.jsonl

if [ ! -s "$COMB" ]; then
  cat "$MIX7" "$FF" > "$COMB"
  echo "built $COMB rows=$(wc -l < "$COMB")"
fi
if [ "$ARM" = "clean" ]; then
  MIX=$(cat ops/sft/_mix_v7_factfix.json)
  OUT=/root/autodl-tmp/ckpt_sft_224500_v7_factfix.pt
  LOG=/root/_sft224500_factfix.log
else
  MIX=$(cat ops/sft/_mix_v8_style.json)
  OUT=/root/autodl-tmp/ckpt_sft_224500_v8_factfix_style.pt
  LOG=/root/_sft224500_factfix_style.log
fi
echo "ARM=$ARM INIT=$INIT OUT=$OUT"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$INIT" --sft "$COMB" --out "$OUT" \
  --steps 1500 --batch 4 --seq 2048 --lr 1e-6 --warmup 100 --log-every 100 \
  --mix "$MIX" > "$LOG" 2>&1
echo "DONE $OUT $(date '+%F %T')"
