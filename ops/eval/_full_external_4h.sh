#!/bin/bash
set -u
LOG=/root/_dl/full_external_4h.log
exec >> "$LOG" 2>&1
echo "=== full external 4h plan start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
EV=/root/autodl-tmp/eval/external_full
mkdir -p "$EV"
for pair in "v38_soup_v28_replace|/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt" "v37_soup_all|/root/autodl-tmp/quality_new_experts/v37_merge/v37_soup_all.pt"; do
  name="${pair%%|*}"; ckpt="${pair#*|}"
  echo "[$(date '+%H:%M:%S')] $name bfcl400 start"
  "$PY" -u ops/eval/_mbpp_bfcl_ext.py --task bfcl --out "$EV/${name}_bfcl400.jsonl" --ckpt "$ckpt" --data-dir /root/autodl-tmp/external_mbpp_bfcl/data --dtype bf16 --max-new 160 --variant plain
  echo "[$(date '+%H:%M:%S')] $name bfcl400 rc=$?"
  echo "[$(date '+%H:%M:%S')] $name cmmlu2000 start"
  "$PY" -u ops/eval/_external_small_run.py --ckpt "$ckpt" --name "$name" --which cmmlu --data-dir docs/bench/external_full --out-dir "$EV" --cmmlu-file cmmlu_2000.jsonl --resume
  echo "[$(date '+%H:%M:%S')] $name cmmlu2000 rc=$?"
  echo "[$(date '+%H:%M:%S')] $name gsm_full start"
  "$PY" -u ops/eval/_external_gsm_run.py --ckpt "$ckpt" --name "$name" --out-dir "$EV" --data docs/bench/external_full/gsm8k_1319.jsonl --resume
  echo "[$(date '+%H:%M:%S')] $name gsm_full rc=$?"
  echo "[$(date '+%H:%M:%S')] $name ifeval_full start"
  "$PY" -u ops/eval/_external_small_run.py --ckpt "$ckpt" --name "$name" --which ifeval --data-dir docs/bench/external_full --out-dir "$EV" --ifeval-file ifeval_541.jsonl --resume
  echo "[$(date '+%H:%M:%S')] $name ifeval_full rc=$?"
done
echo "FULL_EXTERNAL_4H_DONE $(date '+%F %T')"
