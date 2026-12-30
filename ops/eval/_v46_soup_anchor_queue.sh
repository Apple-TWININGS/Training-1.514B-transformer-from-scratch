#!/bin/bash
# V46 Soup-anchored MoE: second of two new MoE attempts (2026-12-30).
# It waits for V44a story because story is the user's latest priority; V45
# (first MoE) still runs before V44a.
#
# Shared attention/embed/norm: SFT-Soup (v38_soup_v28_replace, 610-v3en 354).
# Experts (router order):
#   e0 = SFT-Soup (always-on anchor)  <- anchor-index 0
#   e1 = V41 math, e2 = V41 tool, e3 = V42 GSM, e4 = UltraData IF arm,
#   e5 = V29 agent+code
# Architecture: V31a-style shared-anchor + top-1 residual routing:
#   mlp(x) = anchor(x) + g(x) * p_top1(x) * expert_top1(x)
# Trains only gate + residual gate, 6000 steps, no aux loss, anchor bias -2.
# The point: start from the current best single model (SFT-Soup 354) and ask
# whether any routed residual from the newer complementary experts is a net gain.
set -u
LOG=/root/_dl/v46_soup_anchor.log
exec >> "$LOG" 2>&1
echo "=== V46 Soup-anchor queue start $(date '+%F %T') ==="
t0=$(date +%s)
while ! grep -q 'V44C_EVAL_DONE' /root/_dl/v44c_eval.log 2>/dev/null; do
  now=$(date +%s)
  if [ $((now - t0)) -gt 21600 ]; then echo "wait timeout after 6h"; break; fi
  sleep 60
done
echo "=== V44c eval done (or timeout); V46 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
SOUP=/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt
M=/root/autodl-tmp/moe_v46_soup_anchor
BOARD=/root/autodl-tmp/eval/board
mkdir -p "$M" "$BOARD"
export EVAL_DTYPE=bf16

if [ ! -f "$M/init/config.json" ]; then
  echo "[$(date '+%H:%M:%S')] build V46 soup-anchor init"
  "$PY" -u ops/train/_build_moe_v23.py \
    --shared "$SOUP" \
    --expert soup="$SOUP" \
    --expert v41_math=/root/autodl-tmp/experts_v23/reasoning_v41_math_v27style.pt \
    --expert v41_tool=/root/autodl-tmp/experts_v23/reasoning_v41_tool_v27style.pt \
    --expert v42_gsm=/root/autodl-tmp/experts_v23/reasoning_v42_gsm_v27style.pt \
    --expert ultradata_if=/root/autodl-tmp/quality_new_experts/ultradata_if_arm.pt \
    --expert v29_agent_code=/root/autodl-tmp/experts_v23/reasoning_v29_agent_code.pt \
    --tok "$TOK" --out "$M/init" --top-k 2 --aux-coef 0.02 --seed 20261228 \
    > /root/_dl/v46_build.log 2>&1
  echo "[$(date '+%H:%M:%S')] V46 build rc=$?"
fi

"$PY" -u ops/train/_v31_anchor_router_train.py \
  --v30-dir "$M/init" --out "$M/v46_router.pt" \
  --data /root/autodl-tmp/sft_v20_extra/router_mix_v23.jsonl --tok "$TOK" \
  --steps 6000 --batch 4 --seq 2048 --lr 1e-3 --warmup 100 \
  --log-every 100 --save-every 1000 --seed 20261228 \
  --init-bias -2.0 --anchor-index 0 \
  > /root/_dl/train_v46_soup_anchor.log 2>&1
echo "[$(date '+%H:%M:%S')] V46 anchor router train rc=$?"

if [ -f "$M/v46_router.pt" ]; then
  V31_ROUTER="$M/v46_router.pt" V31_ANCHOR_INDEX=0 \
    "$PY" -u ops/eval/_v31_anchor_board_run.py --ckpt "$M/init" \
    --out "$BOARD/v46_soup_anchor_610v3en.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] V46 610v3en run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v46_soup_anchor_610v3en.jsonl" \
    --name v46_soup_anchor_v3en --repo . --bench-version v3en \
    > "$BOARD/v46_soup_anchor_610v3en_score.json"
  echo "[$(date '+%H:%M:%S')] V46 610v3en score rc=$?"
else
  echo "[$(date '+%H:%M:%S')] V46 missing router"
fi
echo "V46_SOUPANCHOR_DONE $(date '+%F %T')"
