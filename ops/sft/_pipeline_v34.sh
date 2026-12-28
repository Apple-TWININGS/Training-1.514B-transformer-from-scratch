#!/bin/bash
# V34 English patch arm (SEPARATE small arm):
#   English-monolingual back-translation (zh->en pseudo pairs) + general English corpus.
#   BT is filtered by COMET-22 round-trip + chrF; 5% random pairs inside the BT block
#   to prevent copy collapse.  Domain is capped at ~1/3 of the V33 translation arm.
set -u
LOG=/root/_dl/pipeline_v34.log
exec >> "$LOG" 2>&1
echo "=== pipeline v34 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
G=/root/autodl-tmp/quality_new_experts
EV=/root/autodl-tmp/eval
M=$G/mt_v34
CKPT=/root/autodl-tmp/experts_v23/reasoning_v34_english_patch.pt

# wait for the V33 chain (so the GPU is free and COMET is installed)
t0=$(date +%s)
while ! grep -q 'V33_PIPELINE_DONE\|V33_PIPELINE_DONE_NO_DPO\|V33_PIPELINE_FAIL' /root/_dl/pipeline_v33.log 2>/dev/null; do
  now=$(date +%s); if [ $((now - t0)) -gt 9000 ]; then echo "[$(date '+%H:%M:%S')] wait timeout"; break; fi
  sleep 30
done
echo "[$(date '+%H:%M:%S')] v33 chain done"

BT_CKPT=/root/autodl-tmp/experts_v23/reasoning_v33_mt_dpo.pt
[ -f "$BT_CKPT" ] || BT_CKPT=/root/autodl-tmp/experts_v23/reasoning_v33_mt.pt
echo "[$(date '+%H:%M:%S')] BT generator ckpt=$BT_CKPT"

"$PY" -u ops/sft/_gen_v34_bt.py --ckpt "$BT_CKPT" --out $M/bt_generations.jsonl --num 1000 --max-new 128 --seed 20261230
echo "[$(date '+%H:%M:%S')] bt gen rc=$?"

if /root/comet_venv/bin/python -c "import comet, sacrebleu" >/dev/null 2>&1; then
  HF_ENDPOINT=https://hf-mirror.com /root/comet_venv/bin/python -u ops/sft/_score_v34_bt.py \
    --gens $M/bt_generations.jsonl --out $M/bt_scores.jsonl --batch-size 8 --gpus 1
  echo "[$(date '+%H:%M:%S')] bt score rc=$?"
else
  echo "COMET unavailable -> V34 skipped"; echo "V34_PIPELINE_DONE_NO_COMET $(date '+%F %T')"; exit 0
fi

"$PY" -u ops/sft/_build_v34_patch.py --bt-scores $M/bt_scores.jsonl \
  --out-domain $M/english_patch_v34.gated.jsonl --max-domain-tokens 450000 --bt-frac 0.35 \
  --random-frac 0.05 --comet-min 0.70 --chrf-min 0.45 --explain-frac 0.25 --seed 20261230
echo "[$(date '+%H:%M:%S')] patch domain rc=$?"

"$PY" -u ops/sft/_build_v33_mix.py --domain-jsonl $M/english_patch_v34.gated.jsonl \
  --out $G/reasoning_v34_english_patch_mix.jsonl --summary $G/reasoning_v34_english_patch_mix.summary.json \
  --steps 450 --domain-share 0.72 \
  --eval /root/repo/docs/bench/bench300-v3-1123.json /root/repo/dist/20261122/bench/tool_125.json /root/repo/dist/20261122/bench/supp_200.json /root/repo/docs/bench/expert_probes_v26/all.jsonl /root/repo/docs/bench/expert_suite_v23.jsonl /root/repo/docs/bench/general140_v24.jsonl /root/autodl-tmp/gsm8k_cn_eval.jsonl /root/autodl-tmp/external/gsm8k_test.jsonl /root/autodl-tmp/eval/arith_holdout_200.jsonl /root/autodl-tmp/eval/math_extra_holdout_v31.jsonl /root/repo/docs/bench/agent_probes_v29.jsonl /root/repo/docs/bench/hardbench/*.json
echo "[$(date '+%H:%M:%S')] patch mix rc=$?"

"$PY" -u ops/train/_sft_from_ckpt_051.py --init /root/autodl-tmp/ckpt_a3/latest.pt \
  --sft $G/reasoning_v34_english_patch_mix.jsonl --out "$CKPT" \
  --steps 450 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 60 \
  --log-every 50 --save-every 450 --no-replacement --seed 1337 > /root/_dl/train_v34_english_patch.log 2>&1
echo "[$(date '+%H:%M:%S')] v34 train rc=$?"
[ -f "$CKPT" ] || { echo "V34 FAIL: no ckpt"; echo "V34_PIPELINE_FAIL $(date '+%F %T')"; exit 1; }

"$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" --out $EV/board/v34_english_patch_610v2.jsonl --bench-version v2
echo "[$(date '+%H:%M:%S')] v34 610 run rc=$?"
"$PY" -u ops/eval/_board610_score.py --answers $EV/board/v34_english_patch_610v2.jsonl --name v34_english_patch_v2 --repo . --bench-version v2 > $EV/board/v34_english_patch_610v2_score.json
echo "[$(date '+%H:%M:%S')] v34 610 score rc=$?"
"$PY" -u ops/eval/_board610_noind.py --answers $EV/board/v34_english_patch_610v2.jsonl --repo . --bench-version v2 > $EV/board/v34_english_patch_610v2_noind.txt
"$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" --data docs/bench/expert_probes_v26/all.jsonl --out $EV/probes_v26/v34_english_patch.json --name v34_english_patch
echo "[$(date '+%H:%M:%S')] v34 probes rc=$?"
"$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$CKPT" --tok "$TOK" --data docs/bench/expert_suite_v23.jsonl --out $EV/v34_english_patch_suite.json --name v34_english_patch
echo "[$(date '+%H:%M:%S')] v34 suite rc=$?"
echo "=== pipeline v34 done $(date '+%F %T') ==="
echo "V34_PIPELINE_DONE $(date '+%F %T')"
