#!/bin/bash
# V31/V32 training + evaluation pipeline (5 arms, sequential on the single GPU).
# Recipe: V27-2x -- raw 233k base, full-param, lr 1e-6, warmup 150, pack1/batch1/seq4096,
# no-replacement, ~1 epoch, lr 1e-6, domain 72% / replay 28%.
set -u
LOG=/root/_dl/pipeline_v31.log
exec >> "$LOG" 2>&1
echo "=== pipeline v31 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
G=/root/autodl-tmp/quality_new_experts
EV=/root/autodl-tmp/eval

# wait for the V30 MoE eval + router-confusion analysis (GPU busy) to finish
t0=$(date +%s)
while true; do
  if grep -q 'V30_AFTER_DONE' /root/_dl/v30_after.log 2>/dev/null; then
    echo "[$(date '+%H:%M:%S')] v30 after done"; break
  fi
  if grep -q 'V30_FAIL' /root/_dl/pipeline_v30.log 2>/dev/null; then
    echo "[$(date '+%H:%M:%S')] v30 failed -> proceed anyway"; break
  fi
  now=$(date +%s)
  if [ $((now - t0)) -gt 9000 ]; then
    echo "[$(date '+%H:%M:%S')] wait timeout (150 min) -> proceed"; break
  fi
  sleep 30
done

run_arm () {
  name=$1; mix=$2; steps=$3; extras=$4
  if [ ! -f "$mix" ]; then echo "FATAL: missing mix $mix"; echo "ARM $name FAIL $(date '+%F %T')"; return 1; fi
  echo "=== arm $name train start $(date '+%F %T') steps=$steps mix=$mix ==="
  "$PY" -u ops/train/_sft_from_ckpt_051.py --init /root/autodl-tmp/ckpt_a3/latest.pt \
    --sft "$mix" --out /root/autodl-tmp/experts_v23/reasoning_${name}.pt \
    --steps "$steps" --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 150 \
    --log-every 100 --save-every 1000 --no-replacement --seed 1337 \
    > /root/_dl/train_${name}.log 2>&1
  rc=$?
  echo "[$(date '+%H:%M:%S')] $name train rc=$rc"
  if [ $rc -ne 0 ]; then echo "ARM $name FAIL $(date '+%F %T')"; return 1; fi
  CKPT=/root/autodl-tmp/experts_v23/reasoning_${name}.pt
  if [ ! -f "$CKPT" ]; then echo "ARM $name FAIL: no ckpt"; return 1; fi
  echo "[$(date '+%H:%M:%S')] $name eval start"

  "$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" \
    --out $EV/board/${name}_610v2.jsonl --bench-version v2
  echo "[$(date '+%H:%M:%S')] $name 610 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers $EV/board/${name}_610v2.jsonl \
    --name "${name}_v2" --repo . --bench-version v2 \
    > $EV/board/${name}_610v2_score.json
  echo "[$(date '+%H:%M:%S')] $name 610 score rc=$?"

  mkdir -p $EV/probes_v26
  "$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" \
    --data docs/bench/expert_probes_v26/all.jsonl \
    --out $EV/probes_v26/${name}.json --name "$name"
  echo "[$(date '+%H:%M:%S')] $name probes rc=$?"

  if [ "$extras" = "logic" ]; then
    "$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT" --tok "$TOK" \
      --data /root/autodl-tmp/eval/arith_holdout_200.jsonl \
      --out $EV/${name}_arith_holdout.json --name "$name" --ban 0
    echo "[$(date '+%H:%M:%S')] $name arith rc=$?"
    "$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT" --tok "$TOK" \
      --data /root/autodl-tmp/eval/math_extra_holdout_v31.jsonl \
      --out $EV/${name}_math_extra_holdout.json --name "$name" --ban 0
    echo "[$(date '+%H:%M:%S')] $name math_extra rc=$?"
    "$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" \
      --data docs/bench/expert_suite_v23.jsonl \
      --out $EV/${name}_suite.json --name "$name"
    echo "[$(date '+%H:%M:%S')] $name suite rc=$?"
  elif [ "$extras" = "agent" ]; then
    "$PY" -u ops/eval/_hardbench_v1.py --data-dir docs/bench/hardbench_v1 \
      --model ${name}:${CKPT}:ours --out $EV/hardbench/v1_${name}.json
    echo "[$(date '+%H:%M:%S')] $name hardbench rc=$?"
    mkdir -p $EV/agent_probes_v29_v2
    "$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" \
      --data docs/bench/agent_probes_v29.jsonl \
      --out $EV/agent_probes_v29_v2/${name}.json --name "$name"
    echo "[$(date '+%H:%M:%S')] $name agent probe rc=$?"
  elif [ "$extras" = "english" ]; then
    "$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" \
      --data docs/bench/expert_suite_v23.jsonl \
      --out $EV/${name}_suite.json --name "$name"
    echo "[$(date '+%H:%M:%S')] $name suite rc=$?"
  fi

  echo "[$(date '+%H:%M:%S')] $name eval done"
  echo "ARM ${name} DONE $(date '+%F %T')"
}

run_arm v31_knowledge $G/reasoning_v31_knowledge_mix.jsonl 3500 none
run_arm v31_logic_math $G/reasoning_v31_logic_math_mix.jsonl 3400 logic
run_arm v31_english $G/reasoning_v31_english_mix.jsonl 3200 english
run_arm v32_agent_code $G/reasoning_v32_agent_code_mix.jsonl 5100 agent
run_arm v31_fmt $G/reasoning_v31_fmt_mix.jsonl 3000 none
echo "V31_PIPELINE_DONE $(date '+%F %T')"
