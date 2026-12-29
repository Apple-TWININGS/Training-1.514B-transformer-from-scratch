#!/bin/bash
# V37 expert-combination screen: weight merging of the full-parameter December arms
# (all trained from the same raw base with the same architecture / recipe).
# Candidates:
#   soup_all  = 0.40*base + 0.12 each of V31 knowledge, V31 fmt, V32 agent_code,
#               V33-DPO2 translation, V34 English patch
#   soup_core = 0.50*base + 1/6 each of V31 knowledge, V31 fmt, V32 agent_code
#   ties5     = TIES v2 on the five task vectors (trim 0.2, uniform weights)
set -u
LOG=/root/_dl/v37_merge.log
exec >> "$LOG" 2>&1
echo "=== v37 merge screen start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
EXP=/root/autodl-tmp/experts_v23
OUT=/root/autodl-tmp/quality_new_experts/v37_merge
EV=/root/autodl-tmp/eval
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
BASE=/root/autodl-tmp/ckpt_sft_v102_full.pt
K=$EXP/reasoning_v31_knowledge.pt
F=$EXP/reasoning_v31_fmt.pt
A=$EXP/reasoning_v32_agent_code.pt
T=$EXP/reasoning_v33_mt_dpo2.pt
E=$EXP/reasoning_v34_english_patch.pt
mkdir -p "$OUT"

run_eval () {
  name=$1; ckpt=$2
  "$PY" -u ops/eval/_board610_run.py --ckpt "$ckpt" --out $EV/board/${name}_610v2.jsonl --bench-version v2
  echo "[$(date '+%H:%M:%S')] $name 610 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers $EV/board/${name}_610v2.jsonl --name "${name}_v2" --repo . --bench-version v2 > $EV/board/${name}_610v2_score.json
  "$PY" -u ops/eval/_board610_noind.py --answers $EV/board/${name}_610v2.jsonl --repo . --bench-version v2 > $EV/board/${name}_610v2_noind.txt
  echo "[$(date '+%H:%M:%S')] $name 610 score rc=$?"
  "$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$ckpt" --tok "$TOK" --data docs/bench/expert_probes_v26/all.jsonl --out $EV/probes_v26/${name}.json --name "$name"
  echo "[$(date '+%H:%M:%S')] $name probes rc=$?"
  "$PY" -u ops/eval/_eval_expert_suite.py --ckpt "$ckpt" --tok "$TOK" --data docs/bench/expert_suite_v23.jsonl --out $EV/${name}_suite.json --name "$name"
  echo "[$(date '+%H:%M:%S')] $name suite rc=$?"
}

echo "[$(date '+%H:%M:%S')] soup_all merge start"
"$PY" -u ops/eval/_soup_merge.py --ckpts "$BASE" "$K" "$F" "$A" "$T" "$E" \
  --weights 0.40,0.12,0.12,0.12,0.12,0.12 --out "$OUT/v37_soup_all.pt" > /root/_dl/v37_soup_all_merge.log 2>&1
echo "[$(date '+%H:%M:%S')] soup_all merge rc=$?"
[ -f "$OUT/v37_soup_all.pt" ] && run_eval v37_soup_all "$OUT/v37_soup_all.pt"

echo "[$(date '+%H:%M:%S')] soup_core merge start"
"$PY" -u ops/eval/_soup_merge.py --ckpts "$BASE" "$K" "$F" "$A" \
  --weights 0.50,0.1667,0.1667,0.1666 --out "$OUT/v37_soup_core.pt" > /root/_dl/v37_soup_core_merge.log 2>&1
echo "[$(date '+%H:%M:%S')] soup_core merge rc=$?"
[ -f "$OUT/v37_soup_core.pt" ] && run_eval v37_soup_core "$OUT/v37_soup_core.pt"

echo "[$(date '+%H:%M:%S')] ties5 merge start"
"$PY" -u ops/eval/_ties_merge_v2.py --base "$BASE" --ckpts "$K" "$F" "$A" "$T" "$E" \
  --weights 0.2,0.2,0.2,0.2,0.2 --trim 0.2 --out "$OUT/v37_ties5.pt" > /root/_dl/v37_ties5_merge.log 2>&1
echo "[$(date '+%H:%M:%S')] ties5 merge rc=$?"
[ -f "$OUT/v37_ties5.pt" ] && run_eval v37_ties5 "$OUT/v37_ties5.pt"

echo "=== v37 merge screen done $(date '+%F %T') ==="
echo "V37_MERGE_DONE $(date '+%F %T')"
