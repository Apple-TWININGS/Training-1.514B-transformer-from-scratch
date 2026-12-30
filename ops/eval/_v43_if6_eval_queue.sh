#!/bin/bash
# V43 IF6 soup evaluation — NOT auto-started unless launched. If launched while
# V42 queue is still running, it waits for V42 to finish, then evaluates IF6.
# IF6 = 0.40 SFT-10.2 + 0.10*[V31 knowledge, V31 fmt, V32 agent+code, V33-DPO2, V28 English, IF arm]
set -u
LOG=/root/_dl/v43_if6_eval.log
exec >> "$LOG" 2>&1
echo "=== V43 IF6 soup eval waiter start $(date '+%F %T') ==="
while pgrep -f '[o]ps/eval/_v42_gsm_sft_queue.sh' >/dev/null; do
  sleep 60
done
echo "=== V42 queue gone; V43 IF6 eval start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
CKPT=/root/autodl-tmp/quality_new_experts/v43_if6/v43_soup_if6.pt
BOARD=/root/autodl-tmp/eval/board
EV=/root/autodl-tmp/eval/v43_if6
EXT=/root/autodl-tmp/eval/external_small
mkdir -p "$EV" "$BOARD" "$EXT"
export EVAL_DTYPE=bf16
[ -f "$CKPT" ] || { echo "missing $CKPT"; exit 1; }

echo "[$(date '+%H:%M:%S')] IF6 610-v3en start"
"$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" --out "$BOARD/v43_if6_610v3en.jsonl" --bench-version v3en
echo "[$(date '+%H:%M:%S')] IF6 610-v3en run rc=$?"
"$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v43_if6_610v3en.jsonl" \
  --name "v43_if6_v3en" --repo . --bench-version v3en > "$BOARD/v43_if6_610v3en_score.json"
echo "[$(date '+%H:%M:%S')] IF6 610-v3en score rc=$?"

echo "[$(date '+%H:%M:%S')] IF6 external_small (CMMLU-150 + IFEval-150) start"
"$PY" -u ops/eval/_external_small_run.py --ckpt "$CKPT" --name v43_if6 --out-dir "$EXT"
echo "[$(date '+%H:%M:%S')] IF6 external_small gen rc=$?"
"$PY" -u ops/eval/_score_external_small.py --run-dir "$EXT" --name v43_if6 --out "$EV/v43_if6_external_summary.json"
echo "[$(date '+%H:%M:%S')] IF6 external_small score rc=$?"

echo "[$(date '+%H:%M:%S')] IF6 BFCL-400 start"
"$PY" -u ops/eval/_mbpp_bfcl_ext.py --task bfcl --out "$EV/v43_if6_bfcl400.jsonl" \
  --ckpt "$CKPT" --data-dir /root/autodl-tmp/external_mbpp_bfcl/data \
  --dtype bf16 --max-new 160 --variant plain
echo "[$(date '+%H:%M:%S')] IF6 BFCL-400 rc=$?"

echo "[$(date '+%H:%M:%S')] IF6 GSM100 (max-new 320) start"
"$PY" -u ops/eval/_external_gsm_run.py --ckpt "$CKPT" --name v43_if6_gsm100 \
  --out-dir "$EV" --data docs/bench/external_small/gsm8k_100.jsonl --max-new 320 --resume
echo "[$(date '+%H:%M:%S')] IF6 GSM100 rc=$?"
echo "V43_IF6_EVAL_DONE $(date '+%F %T')"
