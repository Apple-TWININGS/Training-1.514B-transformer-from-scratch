#!/bin/bash
# V31 logic+math v2: V27-2x-style arithmetic+logic (long-form logic_train_80k,
# arithmetic/vertical/GSM) + new logic_v31 + fixed math_extra + reason_cot.
# Runs after the main V31/V32 pipeline; top-1 ablation waits for this.
set -u
LOG=/root/_dl/v31_logic2.log
exec >> "$LOG" 2>&1
echo "=== v31 logic2 queue start $(date '+%F %T') ==="
cd /root/repo || exit 1
while ! grep -q 'V31_PIPELINE_DONE' /root/_dl/pipeline_v31.log 2>/dev/null; do sleep 30; done
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
MIX=/root/autodl-tmp/quality_new_experts/reasoning_v31_logic_math2_mix.jsonl
NAME=v31_logic_math2
CKPT=/root/autodl-tmp/experts_v23/reasoning_${NAME}.pt
EV=/root/autodl-tmp/eval
echo "[$(date '+%H:%M:%S')] logic2 train start"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init /root/autodl-tmp/ckpt_a3/latest.pt \
  --sft "$MIX" --out "$CKPT" --steps 3420 --pack 1 --batch 1 --seq 4096 \
  --lr 1e-6 --warmup 150 --log-every 100 --save-every 1000 --no-replacement --seed 1337 \
  > /root/_dl/train_${NAME}.log 2>&1
echo "[$(date '+%H:%M:%S')] logic2 train rc=$?"
if [ ! -f "$CKPT" ]; then echo "LOGIC2 FAIL: no ckpt"; echo "V31_LOGIC2_DONE $(date '+%F %T')"; exit 1; fi

"$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" --out $EV/board/${NAME}_610v2.jsonl --bench-version v2
echo "[$(date '+%H:%M:%S')] logic2 610 run rc=$?"
"$PY" -u ops/eval/_board610_score.py --answers $EV/board/${NAME}_610v2.jsonl --name "${NAME}_v2" --repo . --bench-version v2 > $EV/board/${NAME}_610v2_score.json
echo "[$(date '+%H:%M:%S')] logic2 610 score rc=$?"
mkdir -p $EV/probes_v26
"$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" --data docs/bench/expert_probes_v26/all.jsonl --out $EV/probes_v26/${NAME}.json --name "$NAME"
echo "[$(date '+%H:%M:%S')] logic2 probes rc=$?"
"$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT" --tok "$TOK" --data /root/autodl-tmp/eval/arith_holdout_200.jsonl --out $EV/${NAME}_arith_holdout.json --name "$NAME" --ban 0
echo "[$(date '+%H:%M:%S')] logic2 arith rc=$?"
"$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT" --tok "$TOK" --data /root/autodl-tmp/eval/math_extra_holdout_v31.jsonl --out $EV/${NAME}_math_extra_holdout.json --name "$NAME" --ban 0
echo "[$(date '+%H:%M:%S')] logic2 math_extra rc=$?"
"$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" --data docs/bench/expert_suite_v23.jsonl --out $EV/${NAME}_suite.json --name "$NAME"
echo "[$(date '+%H:%M:%S')] logic2 suite rc=$?"
echo "V31_LOGIC2_DONE $(date '+%F %T')"
