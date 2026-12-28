#!/bin/bash
# V31/V32 mixes: knowledge / logic_math / agent_code_v32 (+ english/fmt appended later).
# V27-2x recipe: domain 72% / SFT-10.2 replay 28%, ~1 epoch.
set -u
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
G=/root/autodl-tmp/quality_new_experts
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
MIX=/root/autodl-tmp/sft_v20/sft10_2_full_mix_plus_fmt_halluc.jsonl
EVAL="/root/autodl-tmp/gsm8k_cn_eval.jsonl /root/autodl-tmp/external/gsm8k_test.jsonl /root/autodl-tmp/eval/arith_holdout_200.jsonl /root/autodl-tmp/eval/math_extra_holdout_v31.jsonl /root/repo/docs/bench/expert_probes_v26/all.jsonl /root/repo/docs/bench/expert_suite_v23.jsonl /root/repo/docs/bench/general140_v24.jsonl /root/repo/docs/bench/agent_probes_v29.jsonl"

run_mix () {
  domain=$1; out=$2; steps=$3; replay=$4; no_teacher=$5
  echo "=== mix $domain start $(date '+%F %T') ==="
  $PY -u ops/sft/_build_expert_mix_v23.py --domain "$domain" \
    --gated-dir "$G" --teacher "$G/teacher7b.jsonl" --tok "$TOK" --min-score 0.0 \
    --no-teacher-sources "$no_teacher" --domain-share 0.72 \
    --replay-tags e_ind_lang \
  --replay-shares-json "$replay" --steps "$steps" --batch 1 --seq 4096 \
    --replay-mix "$MIX" --out "$G/$out" --extra-eval $EVAL \
    2>&1 | grep -E '^\[avail\]|^  [a-z]|^\[pick\]|^\[replay\]|^\[mix\]|^\[eval\]|Error|Traceback' | tail -45
  echo "=== mix $domain rc=$? $(date '+%F %T') ==="
}

KB_REPLAY='{"safety_eq":0.16,"agent":0.08,"english_fmt":0.08,"v5_replay":0.18,"creative":0.10,"knowledge":0.36,"fmt_halluc":0.04}'
LOGIC_REPLAY='{"safety_eq":0.19,"agent":0.08,"english_fmt":0.08,"v5_replay":0.19,"creative":0.13,"knowledge":0.30,"fmt_halluc":0.03}'
AGENT_REPLAY='{"safety_eq":0.15,"agent":0.18,"english_fmt":0.06,"v5_replay":0.16,"creative":0.10,"knowledge":0.30,"fmt_halluc":0.05}'

run_mix knowledge_v31 reasoning_v31_knowledge_mix.jsonl 3500 "$KB_REPLAY" "kb_facts,kb_api,sft_knowledge,sft_know,sft_short_know,sft_llm_knowledge,subject_civil_exam,subject_chemistry,subject_astronomy,subject_art,subject_chinese_lit,kb_bio,kb_baike"
run_mix logic_math_v31 reasoning_v31_logic_math_mix.jsonl 3400 "$LOGIC_REPLAY" "logic_v27,logic_v31,math_extra_v31,reason_cot,math_phys_cs,cot_zh,gsm8k_cn,gsm8k_en"
run_mix agent_code_v32 reasoning_v32_agent_code_mix.jsonl 5100 "$AGENT_REPLAY" "codetool_v1,dsh_agent,code_exec_v11,codetool_v2_strict,codetool_v2_tool,tool_mix_tool,code_mix_code,agent_loop"
echo "V31_MIX_CORE_DONE $(date '+%F %T')"
