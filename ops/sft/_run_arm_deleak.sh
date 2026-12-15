#!/bin/bash
# 在 051 上：先去泄漏 mix_v7，再训下一臂（2026-12-15）
# 用法：bash ops/sft/_run_arm_deleak.sh [base|factfix80|style80] [init.pt]
#   base       = mix_v7_deleak + V7 权重，无 fact_fix → 干净基线
#   factfix80  = mix_v7_deleak + fact_fix，fact_fix 权重 80（约 19% 采样）
#   style80    = mix_v8_style（降长答/open_chat、提短答）+ fact_fix 80
set -euo pipefail
ARM="${1:-base}"
INIT="${2:-/root/autodl-tmp/ckpt_a3_224500.pt}"
cd /root/repo
PY=/root/miniconda3/bin/python
MIX7=/root/autodl-tmp/mix_v7.dedup.jsonl
DELEAK=/root/autodl-tmp/mix_v7_deleak.jsonl
FF=/root/autodl-tmp/fact_fix-20261215.jsonl

if [ ! -s "$DELEAK" ]; then
  $PY -u ops/sft/_deleak_sft.py --corpus "$MIX7" --out "$DELEAK" \
      --report /root/_deleak_report.md --dropped-out /root/_deleak_dropped.jsonl
fi
if [ "$ARM" = "base" ]; then
  SFT="$DELEAK"; MIX=$(cat ops/sft/_mix_v7_clean.json)
  OUT=/root/autodl-tmp/ckpt_sft_224500_v7_deleak.pt; LOG=/root/_sft224500_deleak.log
else
  COMB=/root/autodl-tmp/mix_v7_deleak_factfix.jsonl
  if [ ! -s "$COMB" ]; then cat "$DELEAK" "$FF" > "$COMB"; fi
  SFT="$COMB"
  if [ "$ARM" = "factfix80" ]; then
    MIX=$(cat ops/sft/_mix_v7_factfix80.json)
    OUT=/root/autodl-tmp/ckpt_sft_224500_v7_deleak_factfix80.pt; LOG=/root/_sft224500_deleak_factfix80.log
  else
    MIX=$(cat ops/sft/_mix_v8_style80.json)
    OUT=/root/autodl-tmp/ckpt_sft_224500_v8_deleak_style80.pt; LOG=/root/_sft224500_deleak_style80.log
  fi
fi
echo "ARM=$ARM INIT=$INIT SFT=$SFT OUT=$OUT"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$INIT" --sft "$SFT" --out "$OUT" \
  --steps 1500 --batch 4 --seq 2048 --lr 1e-6 --warmup 100 --log-every 100 \
  --mix "$MIX" > "$LOG" 2>&1
echo "DONE $OUT $(date '+%F %T')"
