#!/bin/bash
# V33b: second DPO round on IN-DOMAIN short business/contract/tech translation
# prompts (V31's translation.gated.jsonl), self-generated candidates + COMET-22.
# Source prompts match the 610-v2 / probes translation item style; references are
# the gated gold answers (already eval-screened by the V31 builder).
set -u
LOG=/root/_dl/pipeline_v33b.log
exec >> "$LOG" 2>&1
echo "=== pipeline v33b start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
G=/root/autodl-tmp/quality_new_experts
EV=/root/autodl-tmp/eval
M=$G/mt_v33
INIT=/root/autodl-tmp/experts_v23/reasoning_v33_mt_dpo.pt
CKPT=/root/autodl-tmp/experts_v23/reasoning_v33_mt_dpo2.pt
DATA=$G/english_v31/translation.gated.jsonl

t0=$(date +%s)
while ! grep -q 'V34_PIPELINE_DONE\|V34_PIPELINE_FAIL\|V34_PIPELINE_DONE_NO_COMET' /root/_dl/pipeline_v34.log 2>/dev/null; do
  now=$(date +%s); if [ $((now - t0)) -gt 10800 ]; then echo "[$(date '+%H:%M:%S')] wait timeout"; break; fi
  sleep 30
done
echo "[$(date '+%H:%M:%S')] v34 chain done (or timeout); starting v33b"
[ -f "$INIT" ] || { echo "V33B FAIL: missing init $INIT"; echo "V33B_PIPELINE_FAIL $(date '+%F %T')"; exit 1; }
[ -f "$DATA" ] || { echo "V33B FAIL: missing data $DATA"; echo "V33B_PIPELINE_FAIL $(date '+%F %T')"; exit 1; }

"$PY" -u ops/sft/_gen_v33_dpo_candidates.py --ckpt "$INIT" --data "$DATA" \
  --out $M/dpo2_generations.jsonl --num-sources 400 --group 6 --max-new 96 --seed 20261230
echo "[$(date '+%H:%M:%S')] dpo2 gen rc=$?"
HF_ENDPOINT=https://hf-mirror.com /root/comet_venv/bin/python -u ops/sft/_score_v33_comet.py \
  --gens $M/dpo2_generations.jsonl --out $M/dpo2_comet_scores.jsonl --batch-size 8 --gpus 1
echo "[$(date '+%H:%M:%S')] dpo2 comet rc=$?"
"$PY" -u ops/sft/_build_v33_dpo_pairs.py --scores $M/dpo2_comet_scores.jsonl \
  --out $M/dpo2_pairs.jsonl --summary $M/dpo2_pairs.summary.json --gap 0.05 --pairs-per-prompt 2
echo "[$(date '+%H:%M:%S')] dpo2 pairs rc=$?"

"$PY" -u ops/train/_dpo.py --init "$INIT" --pairs $M/dpo2_pairs.jsonl --out "$CKPT" \
  --steps 120 --batch 2 --grad-accum 4 --lr 3e-7 --beta 0.1 --max-len 512 --warmup 10 \
  --save-every 60 --log-every 10 --ref-batch 8 > /root/_dl/train_v33_mt_dpo2.log 2>&1
echo "[$(date '+%H:%M:%S')] dpo2 train rc=$?"
[ -f "$CKPT" ] || { echo "V33B FAIL: no ckpt"; echo "V33B_PIPELINE_FAIL $(date '+%F %T')"; exit 1; }

"$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" --out $EV/board/v33_mt_dpo2_610v2.jsonl --bench-version v2
echo "[$(date '+%H:%M:%S')] dpo2 610 run rc=$?"
"$PY" -u ops/eval/_board610_score.py --answers $EV/board/v33_mt_dpo2_610v2.jsonl --name v33_mt_dpo2_v2 --repo . --bench-version v2 > $EV/board/v33_mt_dpo2_610v2_score.json
"$PY" -u ops/eval/_board610_noind.py --answers $EV/board/v33_mt_dpo2_610v2.jsonl --repo . --bench-version v2 > $EV/board/v33_mt_dpo2_610v2_noind.txt
echo "[$(date '+%H:%M:%S')] dpo2 610 score rc=$?"
"$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" --data docs/bench/expert_probes_v26/all.jsonl --out $EV/probes_v26/v33_mt_dpo2.json --name v33_mt_dpo2
echo "[$(date '+%H:%M:%S')] dpo2 probes rc=$?"
"$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" --data docs/bench/expert_suite_v23.jsonl --out $EV/v33_mt_dpo2_suite.json --name v33_mt_dpo2
echo "[$(date '+%H:%M:%S')] dpo2 suite rc=$?"
echo "=== pipeline v33b done $(date '+%F %T') ==="
echo "V33B_PIPELINE_DONE $(date '+%F %T')"
