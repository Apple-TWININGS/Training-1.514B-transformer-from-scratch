#!/bin/bash
# V35 math arm: Chinese Reasoning Dataset v1 (algebra/geometry/physics/probability/
# sequences/logic) + math_extra, NO arithmetic/vertical/GSM in domain, 28% replay.
# Separate arm for the math_extra weakness; not mixed with arithmetic.
set -u
LOG=/root/_dl/pipeline_v35.log
exec >> "$LOG" 2>&1
echo "=== pipeline v35 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
G=/root/autodl-tmp/quality_new_experts
EV=/root/autodl-tmp/eval
MIX=$G/reasoning_v35_math_mix.jsonl
CKPT=/root/autodl-tmp/experts_v23/reasoning_v35_math.pt

t0=$(date +%s)
while ! grep -q 'V34_PIPELINE_DONE\|V34_PIPELINE_FAIL\|V34_PIPELINE_DONE_NO_COMET' /root/_dl/pipeline_v34.log 2>/dev/null; do
  now=$(date +%s); if [ $((now - t0)) -gt 12600 ]; then echo "[$(date '+%H:%M:%S')] wait timeout"; break; fi
  sleep 30
done
echo "[$(date '+%H:%M:%S')] v34 chain done (or timeout); starting v35"
if [ ! -f "$MIX" ]; then echo "V35 FAIL: missing mix $MIX"; echo "V35_PIPELINE_FAIL $(date '+%F %T')"; exit 1; fi

"$PY" -u ops/train/_sft_from_ckpt_051.py --init /root/autodl-tmp/ckpt_a3/latest.pt \
  --sft "$MIX" --out "$CKPT" \
  --steps 2040 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 150 \
  --log-every 100 --save-every 1000 --no-replacement --seed 1337 > /root/_dl/train_v35_math.log 2>&1
echo "[$(date '+%H:%M:%S')] v35 train rc=$?"
[ -f "$CKPT" ] || { echo "V35 FAIL: no ckpt"; echo "V35_PIPELINE_FAIL $(date '+%F %T')"; exit 1; }

"$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" --out $EV/board/v35_math_610v2.jsonl --bench-version v2
echo "[$(date '+%H:%M:%S')] v35 610 run rc=$?"
"$PY" -u ops/eval/_board610_score.py --answers $EV/board/v35_math_610v2.jsonl --name v35_math_v2 --repo . --bench-version v2 > $EV/board/v35_math_610v2_score.json
echo "[$(date '+%H:%M:%S')] v35 610 score rc=$?"
"$PY" -u ops/eval/_board610_noind.py --answers $EV/board/v35_math_610v2.jsonl --repo . --bench-version v2 > $EV/board/v35_math_610v2_noind.txt

"$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" --data docs/bench/expert_probes_v26/all.jsonl --out $EV/probes_v26/v35_math.json --name v35_math
echo "[$(date '+%H:%M:%S')] v35 probes rc=$?"
"$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" --data docs/bench/expert_suite_v23.jsonl --out $EV/v35_math_suite.json --name v35_math
echo "[$(date '+%H:%M:%S')] v35 suite rc=$?"
"$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT" --tok "$TOK" --data /root/autodl-tmp/eval/arith_holdout_200.jsonl --out $EV/v35_math_arith_holdout.json --name v35_math --ban 0
echo "[$(date '+%H:%M:%S')] v35 arith rc=$?"
"$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT" --tok "$TOK" --data /root/autodl-tmp/eval/math_extra_holdout_v31.jsonl --out $EV/v35_math_math_extra_holdout.json --name v35_math --ban 0
echo "[$(date '+%H:%M:%S')] v35 math_extra rc=$?"
"$PY" -u ops/eval/_eval_chinese_reasoning.py --ckpt "$CKPT" --tok "$TOK" --data /root/autodl-tmp/eval/chinese_reasoning_holdout_v34.jsonl --out $EV/v35_math_cn.json --raw-out $EV/v35_math_cn.raw.jsonl --name v35_math_cn --max-new 512 --ban 3
echo "[$(date '+%H:%M:%S')] v35 chinese_reasoning rc=$?"
echo "=== pipeline v35 done $(date '+%F %T') ==="
echo "V35_PIPELINE_DONE $(date '+%F %T')"
