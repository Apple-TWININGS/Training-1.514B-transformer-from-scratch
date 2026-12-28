#!/bin/bash
set -u
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
G=/root/autodl-tmp/quality_new_experts
$PY -u ops/sft/_build_expert_mix_v23.py --domain english_v31 \
  --gated-dir $G --teacher $G/teacher7b.jsonl --tok /root/autodl-tmp/tokenizer65k/tokenizer.json \
  --min-score 0.0 --no-teacher-sources translation,english_syn,english_vocab,english_grammar,english_qa \
  --domain-share 0.72 --steps 3250 --batch 1 --seq 4096 \
  --replay-tags e_ind_lang \
  --replay-shares-json '{"safety_eq":0.18,"agent":0.08,"english_fmt":0.10,"v5_replay":0.18,"creative":0.12,"knowledge":0.28,"fmt_halluc":0.06}' \
  --replay-mix /root/autodl-tmp/sft_v20/sft10_2_full_mix_plus_fmt_halluc.jsonl \
  --out $G/reasoning_v31_english_mix.jsonl \
  --extra-eval /root/autodl-tmp/gsm8k_cn_eval.jsonl /root/autodl-tmp/external/gsm8k_test.jsonl /root/autodl-tmp/eval/arith_holdout_200.jsonl /root/autodl-tmp/eval/math_extra_holdout_v31.jsonl /root/repo/docs/bench/expert_probes_v26/all.jsonl /root/repo/docs/bench/expert_suite_v23.jsonl /root/repo/docs/bench/general140_v24.jsonl /root/repo/docs/bench/agent_probes_v29.jsonl
echo "EN_MIX_DONE rc=$? $(date '+%F %T')"
