#!/bin/bash
set -u
LOG=/root/_dl/longbudget_gsm.log
exec >> "$LOG" 2>&1
echo "=== longbudget waiter start $(date '+%F %T') ==="
while pgrep -f '[o]ps/eval/_full_external_4h.sh' >/dev/null; do sleep 60; done
echo "=== 4h job ended; longbudget start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
CKPT=/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt
EV=/root/autodl-tmp/eval/longbudget
mkdir -p "$EV"
export EVAL_DTYPE=bf16
# 1) greedy, long budget
"$PY" -u ops/eval/_longbudget_gsm_run.py --ckpt "$CKPT" --name v38_soup_v28_replace --out-dir "$EV" --tag greedy1024 --max-new 1024 --samples 1 --temperature 0
"$PY" -u ops/eval/_longbudget_gsm_run.py --ckpt "$CKPT" --name v38_soup_v28_replace --out-dir "$EV" --tag greedy2048 --max-new 2048 --samples 1 --temperature 0
# 2) sampling: T=0.6, top-p 0.95, top-k 20, 4 samples
"$PY" -u ops/eval/_longbudget_gsm_run.py --ckpt "$CKPT" --name v38_soup_v28_replace --out-dir "$EV" --tag sample4_1024 --max-new 1024 --samples 4 --temperature 0.6 --top-p 0.95 --top-k 20
echo "LONGBUDGET_GSM_DONE $(date '+%F %T')"
