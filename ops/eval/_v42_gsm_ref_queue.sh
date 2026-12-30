#!/bin/bash
# Fair-cap GSM8K-100 references after V42 probe:
#   SFT-Soup @320, SFT-10.2 @320, V42 SFT @200.
# This lets us compare V42's 16/100 @320 against current best at the same cap.
set -u
LOG=/root/_dl/v42_gsm_ref.log
exec >> "$LOG" 2>&1
echo "=== V42 GSM ref waiter start $(date '+%F %T') ==="
while pgrep -f '[o]ps/eval/_v42_gsm_probe_queue.sh' >/dev/null; do
  sleep 60
done
echo "=== probe queue gone; V42 GSM refs start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
EV=/root/autodl-tmp/eval/v42_ref
mkdir -p "$EV"
export EVAL_DTYPE=bf16
DATA=docs/bench/external_small/gsm8k_100.jsonl
"$PY" -u ops/eval/_external_gsm_run.py --ckpt /root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt \
  --name v38_soup_v28_replace_320 --out-dir "$EV" --data "$DATA" --max-new 320 --resume
echo "[$(date '+%H:%M:%S')] SFT-Soup 320 rc=$?"
"$PY" -u ops/eval/_external_gsm_run.py --ckpt /root/autodl-tmp/ckpt_sft_v102_full.pt \
  --name base_sft102_320 --out-dir "$EV" --data "$DATA" --max-new 320 --resume
echo "[$(date '+%H:%M:%S')] SFT-10.2 320 rc=$?"
"$PY" -u ops/eval/_external_gsm_run.py --ckpt /root/autodl-tmp/experts_v23/reasoning_v42_gsm_v27style.pt \
  --name v42_gsm_200 --out-dir "$EV" --data "$DATA" --max-new 200 --resume
echo "[$(date '+%H:%M:%S')] V42 SFT 200 rc=$?"
echo "V42_GSM_REF_DONE $(date '+%F %T')"
