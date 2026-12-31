#!/bin/bash
# Night queue 2 (after V46): evaluate the IF-think arm that a timed-out old
# queue trained at 00:58-01:29, then probe SFT-Soup v2 candidates that swap in
# the overnight arms (tool soup 67.0% BFCL / 610 344, V42b GSM100 17 / 610 344,
# V41b WMT 0.7248 / 610 325).
set -u
LOG=/root/_dl/night2_post_v46.log
exec >> "$LOG" 2>&1
echo "=== night2 post-V46 queue start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
G=/root/autodl-tmp/quality_new_experts
N="$G/night_20261231"
BOARD=/root/autodl-tmp/eval/board
EVIF=/root/autodl-tmp/eval/ultradata_if_think
SOUP=/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt
TOOLSOUP="$N/tool_soup_v41v32_6040.pt"
V42B=/root/autodl-tmp/experts_v23/reasoning_v42b_omi_gsm.pt
V41B=/root/autodl-tmp/experts_v23/reasoning_v41b_mt_pure.pt
V31K=/root/autodl-tmp/experts_v23/reasoning_v31_knowledge.pt
V31F=/root/autodl-tmp/experts_v23/reasoning_v31_fmt.pt
V28E=/root/autodl-tmp/experts_v23/reasoning_v28_english.pt
BASE=/root/autodl-tmp/ckpt_sft_v102_full.pt
mkdir -p "$N" "$BOARD" "$EVIF"
export EVAL_DTYPE=bf16

# wait for V46 (main night queue writes the marker to its own log)
t0=$(date +%s)
while ! grep -q 'V46_SOUPANCHOR_DONE' /root/_dl/night_v41c_tool_v46.log 2>/dev/null; do
  if [ $(( $(date +%s) - t0 )) -gt 7200 ]; then echo "V46 wait timeout"; break; fi
  sleep 20
done
echo "[$(date '+%T')] V46 done (or timeout)"
past_cutoff() { [ "$(date +%H%M)" -ge 0318 ]; }

# ---------------- A. IF-think arm (trained by timed-out 6h queue) ----------------
IFCKPT="$G/ultradata_if_think.pt"
if [ -f "$IFCKPT" ] && ! past_cutoff; then
  echo "[$(date '+%T')] IF-think eval start"
  "$PY" -u ops/eval/_board610_run.py --ckpt "$IFCKPT" --out "$BOARD/ultradata_if_think_610v3en.jsonl" --bench-version v3en
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/ultradata_if_think_610v3en.jsonl" --name ultradata_if_think_v3en --repo . --bench-version v3en > "$BOARD/ultradata_if_think_610v3en_score.json"
  echo "[$(date '+%T')] IF-think 610 done"
  "$PY" -u ops/eval/_external_small_run.py --ckpt "$IFCKPT" --name ultradata_if_think --data-dir docs/bench/external_small --out-dir "$EVIF" --which ifeval --resume
  echo "[$(date '+%T')] IF-think ifeval run rc=$?"
  "$PY" -u ops/eval/_score_one_external.py --run-dir "$EVIF" --name ultradata_if_think --which ifeval --data-dir docs/bench/external_small --out "$EVIF/ultradata_if_think_ifeval_score.json"
  echo "[$(date '+%T')] IF-think ifeval score rc=$?"
fi
echo "IF_THINK_EVAL_DONE $(date '+%F %T')"

merge_and_eval() {
  local name="$1" weights="$2"; shift 2
  local ckpts=("$@")
  if [ ! -f "$N/${name}.pt" ]; then
    "$PY" -u ops/eval/_soup_merge.py --ckpts "${ckpts[@]}" --weights "$weights" --out "$N/${name}.pt" > "/root/_dl/merge_${name}.log" 2>&1
    echo "[$(date '+%T')] merge ${name} rc=$?"
  fi
  if [ -f "$N/${name}.pt" ]; then
    "$PY" -u ops/eval/_board610_run.py --ckpt "$N/${name}.pt" --out "$BOARD/${name}_610v3en.jsonl" --bench-version v3en
    "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/${name}_610v3en.jsonl" --name "${name}_v3en" --repo . --bench-version v3en > "$BOARD/${name}_610v3en_score.json"
    echo "[$(date '+%T')] ${name} done"
  fi
}

# B. direct swap: SFT-Soup recipe with V32->tool soup and V33-DPO2->V41b
if ! past_cutoff; then
  merge_and_eval soup_v2_swap 0.40,0.12,0.12,0.12,0.12,0.12 \
    "$BASE" "$V31K" "$V31F" "$TOOLSOUP" "$V41B" "$V28E"
fi
echo "SOUP_V2_SWAP_DONE $(date '+%F %T')"

# C. swap + add V42b (0.36 base + 0.10 x 5 experts + 0.14 V42b)
if ! past_cutoff; then
  merge_and_eval soup_v2_add 0.36,0.10,0.10,0.10,0.10,0.10,0.14 \
    "$BASE" "$V31K" "$V31F" "$TOOLSOUP" "$V41B" "$V28E" "$V42B"
fi
echo "SOUP_V2_ADD_DONE $(date '+%F %T')"

# D. SFT-Soup + tool soup + V42b
if ! past_cutoff; then
  merge_and_eval soup_v2_on 0.70,0.15,0.15 "$SOUP" "$TOOLSOUP" "$V42B"
fi
echo "SOUP_V2_ON_DONE $(date '+%F %T')"

# E. SFT-Soup + tool soup + V42b + V41b
if ! past_cutoff; then
  merge_and_eval soup_v2_mix 0.62,0.14,0.12,0.12 "$SOUP" "$TOOLSOUP" "$V42B" "$V41B"
fi
echo "SOUP_V2_MIX_DONE $(date '+%F %T')"
echo "NIGHT2_QUEUE_DONE $(date '+%F %T')"
