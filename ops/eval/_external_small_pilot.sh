#!/bin/bash
set -u
LOG=/root/_dl/external_small.log
exec >> "$LOG" 2>&1
echo "=== external_small clean start $(date '+%F %T') ==="
cd /root/repo || exit 1
export EVAL_DTYPE=bf16
PY=/root/miniconda3/bin/python
EV=/root/autodl-tmp/eval/external_small
mkdir -p "$EV"
run () {
  name=$1; ckpt=$2
  echo "[$(date '+%H:%M:%S')] $name start"
  "$PY" -u ops/eval/_external_small_run.py --ckpt "$ckpt" --name "$name" --out-dir "$EV"
  echo "[$(date '+%H:%M:%S')] $name rc=$?"
}
run base_sft102 /root/autodl-tmp/ckpt_sft_v102_full.pt
run v37_soup_all /root/autodl-tmp/quality_new_experts/v37_merge/v37_soup_all.pt
run v38_soup_v32_20_v28 /root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v32_20_v28.pt
echo "EXTERNAL_SMALL_DONE $(date '+%F %T')"
