#!/bin/bash
set -u
LOG=/root/_dl/arith_external.log
exec >> "$LOG" 2>&1
echo "=== arith external waiter start $(date '+%F %T') ==="
while pgrep -f '[o]ps/eval/_longbudget_gsm_queue.sh' >/dev/null; do sleep 60; done
echo "=== longbudget ended; arith external start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
EV=/root/autodl-tmp/eval/external_full
export EVAL_DTYPE=bf16
for pair in "v27_arith_logic_2x|/root/autodl-tmp/experts_v23/reasoning_v27_arith_logic_2x.pt" "base_sft102|/root/autodl-tmp/ckpt_sft_v102_full.pt" "v38_soup_v28_replace|/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt"; do
  name="${pair%%|*}"; ckpt="${pair#*|}"
  echo "[$(date '+%H:%M:%S')] $name deepmind_arith start"
  "$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$ckpt" --tok "$TOK" --data docs/bench/external_full/deepmind_arith_500.jsonl --out "$EV/${name}_deepmind_arith.json" --name "$name" --max-new 96
  echo "[$(date '+%H:%M:%S')] $name deepmind_arith rc=$?"
  echo "[$(date '+%H:%M:%S')] $name asdiv start"
  "$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$ckpt" --tok "$TOK" --data docs/bench/external_full/asdiv_500.jsonl --out "$EV/${name}_asdiv.json" --name "$name" --max-new 200
  echo "[$(date '+%H:%M:%S')] $name asdiv rc=$?"
done
echo "ARITH_EXTERNAL_DONE $(date '+%F %T')"
