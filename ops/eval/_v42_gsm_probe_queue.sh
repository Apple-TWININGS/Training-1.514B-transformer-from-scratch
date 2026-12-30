#!/bin/bash
# V42 GSM8K-train pass-rate probe — waits for IF6 eval to finish, then samples
# 512 train prompts with the V42 SFT policy (G=8, temp .9, max-new 320) and
# writes mixed prompts for a possible short GRPO pilot. Does NOT train.
set -u
LOG=/root/_dl/v42_gsm_probe.log
exec >> "$LOG" 2>&1
echo "=== V42 probe waiter start $(date '+%F %T') ==="
while pgrep -f '[o]ps/eval/_v43_if6_eval_queue.sh' >/dev/null; do
  sleep 60
done
echo "=== IF6 eval queue gone; V42 probe start $(date '+%F %T') ==="
cd /root/repo || exit 1
CKPT=/root/autodl-tmp/experts_v23/reasoning_v42_gsm_v27style.pt
POOL=/root/autodl-tmp/quality_new_experts/v42/v42_gsm_en_train_pool.jsonl
OUT=/root/autodl-tmp/quality_new_experts/v42/gsm_probe.jsonl
[ -f "$CKPT" ] || { echo "missing $CKPT"; exit 1; }
[ -f "$POOL" ] || { echo "missing $POOL"; exit 1; }
export EVAL_DTYPE=bf16
/root/miniconda3/bin/python -u ops/eval/_v42_gsm_probe.py \
  --init "$CKPT" --pool "$POOL" --out "$OUT" --n 512 --group 8 --max-new 320
RC=$?
echo "[$(date '+%H:%M:%S')] V42 probe rc=$RC"
echo "V42_GSM_PROBE_DONE $(date '+%F %T')"
