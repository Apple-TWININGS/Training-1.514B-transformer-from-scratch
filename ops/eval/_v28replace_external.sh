#!/bin/bash
set -u
LOG=/root/_dl/v28replace_external.log
exec >> "$LOG" 2>&1
echo "=== v28_replace external start $(date '+%F %T') ==="
cd /root/repo || exit 1
export EVAL_DTYPE=bf16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/miniconda3/bin/python
EV=/root/autodl-tmp/eval/external_small
DATA=/root/autodl-tmp/external_mbpp_bfcl/data
NAME=v38_soup_v28_replace
CKPT=/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt
mkdir -p "$EV"
echo "[$(date '+%H:%M:%S')] panel A start"
"$PY" -u ops/eval/_external_small_run.py --ckpt "$CKPT" --name "$NAME" --out-dir "$EV"
echo "[$(date '+%H:%M:%S')] panel A rc=$?"
echo "[$(date '+%H:%M:%S')] gsm start"
"$PY" -u ops/eval/_external_gsm_run.py --ckpt "$CKPT" --name "$NAME" --out-dir "$EV" --data docs/bench/external_small/gsm8k_100.jsonl
echo "[$(date '+%H:%M:%S')] gsm rc=$?"
echo "[$(date '+%H:%M:%S')] bfcl start"
"$PY" -u ops/eval/_mbpp_bfcl_ext.py --task bfcl --out "$EV/${NAME}_bfcl.jsonl" --ckpt "$CKPT" --data-dir "$DATA" --dtype bf16 --max-new 160 --variant plain --limit 100
echo "[$(date '+%H:%M:%S')] bfcl rc=$?"
echo "V28REPLACE_EXTERNAL_DONE $(date '+%F %T')"
