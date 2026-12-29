#!/bin/bash
# V31 S0: complete the MLP-only single-expert diagnostic for the V30 expert set.
# For each expert: SFT-10.2 attention/embedding/norm + that expert's MLP, then
# 610-v2 (same ruler as V30 / V29-MLP 329).  Existing V29/V24/V28/V5 MLP-only
# scores are reused; this fills V27-2x, V25, V21 codetool, V21 story.
set -u
LOG=/root/_dl/v31_s0_mlp_diag.log
exec >> "$LOG" 2>&1
echo "=== V31 S0 MLP-only diagnostic start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
EV=/root/autodl-tmp/eval/board
TMP=/root/autodl-tmp/v31_tmp_mlp
BASE=/root/autodl-tmp/ckpt_sft_v102_full.pt
mkdir -p "$EV" "$TMP"
run_one () {
  name="$1"; expert="$2"
  ckpt="$TMP/mlp_only_${name}.pt"
  out="$EV/mlp_only_${name}_on_sft102_610v2.jsonl"
  score="$EV/mlp_only_${name}_on_sft102_610v2_score.json"
  echo "[$(date '+%H:%M:%S')] $name transplant start"
  "$PY" /root/_mlp_transplant.py --base "$BASE" --expert "$expert" --out "$ckpt"
  echo "[$(date '+%H:%M:%S')] $name transplant rc=$?"
  "$PY" -u ops/eval/_board610_run.py --ckpt "$ckpt" --out "$out" --bench-version v2
  echo "[$(date '+%H:%M:%S')] $name 610v2 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$out" --name "mlp_only_${name}_v2" --repo . --bench-version v2 > "$score"
  echo "[$(date '+%H:%M:%S')] $name 610v2 score rc=$? -> $score"
  # keep the transplanted checkpoint: it is small compared with disk and may be
  # needed for a later attention-delta diagnostic.
}
run_one v27_2x /root/autodl-tmp/experts_v23/reasoning_v27_arith_logic_2x.pt
run_one v25 /root/autodl-tmp/experts_v23/reasoning_v25_frombase.pt
run_one v21_codetool /root/autodl-tmp/ckpt_sft_233000_v21_codetool.pt
run_one v21_story /root/autodl-tmp/ckpt_sft_v21_story_from102.pt
echo "V31_S0_DONE $(date '+%F %T')"
