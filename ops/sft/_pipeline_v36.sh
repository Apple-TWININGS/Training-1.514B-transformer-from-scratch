#!/bin/bash
# V36 verifiable-reward RLVR: GRPO on SynLogic (easy/hard) + Enigmata with rule rewards.
# Policy/ref = SFT-10.2 base (highest probes logic 33, baseline SynLogic/Enigmata 3.3%).
# Eval = 610-v2 / probes / suite for regression + logic RLVR validation (300 items).
set -u
LOG=/root/_dl/pipeline_v36.log
exec >> "$LOG" 2>&1
echo "=== pipeline v36 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
G=/root/autodl-tmp/quality_new_experts
EV=/root/autodl-tmp/eval
OUTDIR=$G/v36_rlvr
CKPT=$OUTDIR/ckpt_grpo_logic_v36.pt
mkdir -p "$OUTDIR"

t0=$(date +%s)
while ! grep -q 'V35_PIPELINE_DONE\|V35_PIPELINE_FAIL' /root/_dl/pipeline_v35.log 2>/dev/null; do
  now=$(date +%s); if [ $((now - t0)) -gt 16200 ]; then echo "[$(date '+%H:%M:%S')] wait timeout"; break; fi
  sleep 30
done
echo "[$(date '+%H:%M:%S')] v35 chain done (or timeout); starting v36"
if [ ! -f $G/logic_rlvr_pool_v36.jsonl ]; then echo "V36 FAIL: missing pool"; echo "V36_PIPELINE_FAIL $(date '+%F %T')"; exit 1; fi

"$PY" -u ops/train/_grpo.py --init /root/autodl-tmp/ckpt_sft_v102_full.pt \
  --ref /root/autodl-tmp/ckpt_sft_v102_full.pt \
  --pool $G/logic_rlvr_pool_v36.jsonl --out "$CKPT" --tok "$TOK" \
  --reward-module ops/train/_rl_reward_logic.py \
  --steps 150 --prompts 8 --group 8 --max-new 256 --lr 1e-6 --warmup 20 --kl 0.001 \
  --clip 0.2 --temp 0.9 --top-p 0.95 --max-prompt-len 2048 --micro-batch 2 \
  --save-every 100 --log-every 10 > /root/_dl/train_v36_grpo.log 2>&1
echo "[$(date '+%H:%M:%S')] v36 grpo rc=$?"
[ -f "$CKPT" ] || { echo "V36 FAIL: no ckpt"; echo "V36_PIPELINE_FAIL $(date '+%F %T')"; exit 1; }

# 1) logic RLVR validation (300 items, interleaved by source/task)
"$PY" -u ops/eval/_eval_logic_rlvr.py --ckpt "$CKPT" --out $EV/v36_logic_rlvr_300.json \
  --data $G/logic_rlvr_eval_v36.jsonl --limit 300 --max-new 256
echo "[$(date '+%H:%M:%S')] v36 logic eval rc=$?"
# 2) 610-v2 + probes + suite (general regression)
"$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" --out $EV/board/v36_logic_rlvr_610v2.jsonl --bench-version v2
echo "[$(date '+%H:%M:%S')] v36 610 run rc=$?"
"$PY" -u ops/eval/_board610_score.py --answers $EV/board/v36_logic_rlvr_610v2.jsonl --name v36_logic_rlvr_v2 --repo . --bench-version v2 > $EV/board/v36_logic_rlvr_610v2_score.json
"$PY" -u ops/eval/_board610_noind.py --answers $EV/board/v36_logic_rlvr_610v2.jsonl --repo . --bench-version v2 > $EV/board/v36_logic_rlvr_610v2_noind.txt
echo "[$(date '+%H:%M:%S')] v36 610 score rc=$?"
"$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" --data docs/bench/expert_probes_v26/all.jsonl --out $EV/probes_v26/v36_logic_rlvr.json --name v36_logic_rlvr
echo "[$(date '+%H:%M:%S')] v36 probes rc=$?"
"$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" --data docs/bench/expert_suite_v23.jsonl --out $EV/v36_logic_rlvr_suite.json --name v36_logic_rlvr
echo "[$(date '+%H:%M:%S')] v36 suite rc=$?"
echo "=== pipeline v36 done $(date '+%F %T') ==="
echo "V36_PIPELINE_DONE $(date '+%F %T')"
