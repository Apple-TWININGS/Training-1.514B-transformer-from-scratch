#!/bin/bash
set -u
LOG=/root/_dl/v25_new65_oldarms.log
exec >> "$LOG" 2>&1
echo "=== old arms new65 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
OUT=/root/autodl-tmp/eval/v25_new65
mkdir -p "$OUT"
run () {
  name=$1; ckpt=$2; out="$OUT/${name}_new65.jsonl"
  if [ -s "$out" ] && [ "$(wc -l < "$out")" -ge 65 ]; then echo "[$(date '+%H:%M:%S')] skip $name (exists)"; return; fi
  echo "[$(date '+%H:%M:%S')] $name start"
  "$PY" -u ops/eval/_v25_new65_run.py --ckpt "$ckpt" --out "$out"
  echo "[$(date '+%H:%M:%S')] $name rc=$?"
}
run v21_codetool /root/autodl-tmp/ckpt_sft_233000_v21_codetool.pt
run v21_story /root/autodl-tmp/ckpt_sft_v21_story_from102.pt
run v24_frombase /root/autodl-tmp/experts_v23/reasoning_v24_frombase.pt
run v25_frombase /root/autodl-tmp/experts_v23/reasoning_v25_frombase.pt
run v27_arith_logic /root/autodl-tmp/experts_v23/reasoning_v27_arith_logic.pt
run v27_arith_logic_2x /root/autodl-tmp/experts_v23/reasoning_v27_arith_logic_2x.pt
run v29_agent_code /root/autodl-tmp/experts_v23/reasoning_v29_agent_code.pt
run v31_english /root/autodl-tmp/experts_v23/reasoning_v31_english.pt
run v31_logic_math /root/autodl-tmp/experts_v23/reasoning_v31_logic_math.pt
run v31_logic_math2 /root/autodl-tmp/experts_v23/reasoning_v31_logic_math2.pt
run v33_mt /root/autodl-tmp/experts_v23/reasoning_v33_mt.pt
run v35_math /root/autodl-tmp/experts_v23/reasoning_v35_math.pt
run v36_logic_rlvr /root/autodl-tmp/quality_new_experts/v36_rlvr/ckpt_grpo_logic_v36.pt
run v5clean /root/autodl-tmp/ckpt_sft_233000_v5_style80_deleak.pt
run mlp_only_v24_on_sft102 /root/autodl-tmp/experts_v23/mlp_only_v24_on_sft102.pt
run mlp_only_v28_on_sft102 /root/autodl-tmp/experts_v23/mlp_only_v28_on_sft102.pt
run mlp_only_v29_on_sft102 /root/autodl-tmp/experts_v23/mlp_only_v29_on_sft102.pt
run mlp_only_v5clean_on_sft102 /root/autodl-tmp/experts_v23/mlp_only_v5clean_on_sft102.pt
echo "V25_NEW65_OLDARMS_DONE $(date '+%F %T')"
