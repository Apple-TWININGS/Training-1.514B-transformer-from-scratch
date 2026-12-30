#!/bin/bash
# Wait for the V42 train probe to write mixed prompts, then launch a short
# one-pass GRPO pilot (60 steps x 4 prompts x G8, KL 0.04, max-new 320).
# The GRPO script shrinks STEPS if the mixed pool is smaller than 240 and
# exits if it is below MINPOOL=100. It evaluates 610 + GSM100 only; FULL=1
# (full GSM1319) is left for a follow-up if GSM100 improves.
set -u
LOG=/root/_dl/v42_gsm_grpo_launch.log
exec >> "$LOG" 2>&1
echo "=== V42 GRPO launch waiter start $(date '+%F %T') ==="
while pgrep -f '[o]ps/eval/_v42_gsm_probe_queue.sh' >/dev/null; do
  sleep 30
done
echo "=== probe queue gone; V42 GRPO pilot start $(date '+%F %T') ==="
cd /root/repo || exit 1
MIXED=/root/autodl-tmp/quality_new_experts/v42/gsm_probe_mixed.jsonl
[ -f "$MIXED" ] || { echo "missing $MIXED"; exit 1; }
STEPS=60 PROMPTS=4 GROUP=8 MAXNEW=320 LR=1e-6 KL=0.04 FULL=0 \
  bash ops/eval/_v42_gsm_grpo_pilot_queue.sh
echo "V42_GRPO_LAUNCH_WAITER_DONE $(date '+%F %T')"
