#!/bin/bash
# V33 English translation arm: eval after SFT -> self-generated candidates ->
# COMET-22 top/bottom pairs -> DPO -> eval.  (English patch V34 is separate.)
set -u
LOG=/root/_dl/pipeline_v33.log
exec >> "$LOG" 2>&1
echo "=== pipeline v33 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
G=/root/autodl-tmp/quality_new_experts
EV=/root/autodl-tmp/eval
CKPT=/root/autodl-tmp/experts_v23/reasoning_v33_mt.pt
DPO_CKPT=/root/autodl-tmp/experts_v23/reasoning_v33_mt_dpo.pt
M=$G/mt_v33

# ---- wait for the SFT checkpoint ------------------------------------------
t0=$(date +%s)
while [ ! -f "$CKPT" ]; do
  if grep -q 'Traceback\|CUDA out of memory' /root/_dl/train_v33_mt.log 2>/dev/null; then
    echo "[$(date '+%H:%M:%S')] SFT failure detected"; break
  fi
  now=$(date +%s)
  if [ $((now - t0)) -gt 7200 ]; then echo "[$(date '+%H:%M:%S')] wait timeout"; break; fi
  sleep 30
done
sleep 20
if [ ! -f "$CKPT" ]; then echo "V33 FAIL: no SFT ckpt"; echo "V33_PIPELINE_FAIL $(date '+%F %T')"; exit 1; fi
echo "[$(date '+%H:%M:%S')] SFT ckpt ready"

run_eval () {
  name=$1; ckpt=$2
  "$PY" -u ops/eval/_board610_run.py --ckpt "$ckpt" --out $EV/board/${name}_610v2.jsonl --bench-version v2
  echo "[$(date '+%H:%M:%S')] $name 610 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers $EV/board/${name}_610v2.jsonl --name "${name}_v2" --repo . --bench-version v2 > $EV/board/${name}_610v2_score.json
  echo "[$(date '+%H:%M:%S')] $name 610 score rc=$?"
  "$PY" -u ops/eval/_board610_noind.py --answers $EV/board/${name}_610v2.jsonl --repo . --bench-version v2 > $EV/board/${name}_610v2_noind.txt
  echo "[$(date '+%H:%M:%S')] $name noind rc=$?"
  mkdir -p $EV/probes_v26
  "$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$ckpt" --tok "$TOK" --data docs/bench/expert_probes_v26/all.jsonl --out $EV/probes_v26/${name}.json --name "$name"
  echo "[$(date '+%H:%M:%S')] $name probes rc=$?"
  "$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$ckpt" --tok "$TOK" --data docs/bench/expert_suite_v23.jsonl --out $EV/${name}_suite.json --name "$name"
  echo "[$(date '+%H:%M:%S')] $name suite rc=$?"
}

# ---- V33 SFT eval ----------------------------------------------------------
run_eval v33_mt "$CKPT"
echo "[$(date '+%H:%M:%S')] v33_mt eval done"

# ---- DPO stage-1: self-generated candidates ---------------------------------
"$PY" -u ops/sft/_gen_v33_dpo_candidates.py --ckpt "$CKPT" \
  --data $M/translation_v33.gated.jsonl --out $M/dpo_generations.jsonl \
  --num-sources 400 --group 6 --max-new 96 --seed 20261229
echo "[$(date '+%H:%M:%S')] dpo gen rc=$?"

# ---- DPO stage-2: COMET-22 --------------------------------------------------
t0=$(date +%s)
while ! /root/comet_venv/bin/python -c "import comet, sacrebleu" >/dev/null 2>&1; do
  now=$(date +%s); if [ $((now - t0)) -gt 2400 ]; then echo "comet install wait timeout"; break; fi
  sleep 20
done
if /root/comet_venv/bin/python -c "import comet, sacrebleu" >/dev/null 2>&1; then
  HF_ENDPOINT=https://hf-mirror.com /root/comet_venv/bin/python -u ops/sft/_score_v33_comet.py \
    --gens $M/dpo_generations.jsonl --out $M/dpo_comet_scores.jsonl --batch-size 8 --gpus 1
  echo "[$(date '+%H:%M:%S')] comet score rc=$?"
  "$PY" -u ops/sft/_build_v33_dpo_pairs.py --scores $M/dpo_comet_scores.jsonl \
    --out $M/dpo_pairs.jsonl --summary $M/dpo_pairs.summary.json --gap 0.05 --pairs-per-prompt 2
  echo "[$(date '+%H:%M:%S')] dpo pairs rc=$?"
else
  echo "COMET unavailable -> skip DPO"; echo "V33_PIPELINE_DONE_NO_DPO $(date '+%F %T')"; exit 0
fi

# ---- DPO training -----------------------------------------------------------
if [ -f $M/dpo_pairs.jsonl ]; then
  "$PY" -u ops/train/_dpo.py --init "$CKPT" --pairs $M/dpo_pairs.jsonl --out "$DPO_CKPT" \
    --steps 150 --batch 2 --grad-accum 4 --lr 5e-7 --beta 0.1 --max-len 512 --warmup 10 \
    --save-every 100 --log-every 10 --ref-batch 8 > /root/_dl/train_v33_mt_dpo.log 2>&1
  echo "[$(date '+%H:%M:%S')] dpo train rc=$?"
fi
if [ -f "$DPO_CKPT" ]; then
  run_eval v33_mt_dpo "$DPO_CKPT"
  echo "[$(date '+%H:%M:%S')] v33_mt_dpo eval done"
fi
echo "=== pipeline v33 done $(date '+%F %T') ==="
echo "V33_PIPELINE_DONE $(date '+%F %T')"
