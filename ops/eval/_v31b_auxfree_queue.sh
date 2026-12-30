#!/bin/bash
# V31b: V31a shared-anchor + top-1 residual router, now with DeepSeek-V3-style
# aux-free selection bias (bias only affects top-1 selection, not gate value).
# Same 6000-step recipe/init/data as V31a; logs route load entropy, gate entropy,
# CV/max-min, dead experts and bias magnitude. Runs after V41 mt_en clean.
set -u
LOG=/root/_dl/v31b_auxfree.log
exec >> "$LOG" 2>&1
echo "=== V31b aux-free waiter start $(date '+%F %T') ==="
t0=$(date +%s)
while ! grep -q 'V41_MT_EN_CLEAN_DONE' /root/_dl/v41_mt_en_clean.log 2>/dev/null; do
  now=$(date +%s)
  if [ $((now - t0)) -gt 21600 ]; then echo "wait timeout after 6h"; break; fi
  sleep 120
done
echo "=== V41 queue done (or timeout); V31b start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
V30=/root/autodl-tmp/moe_v30/router
V31=/root/autodl-tmp/v31
BOARD=/root/autodl-tmp/eval/board
mkdir -p "$V31" "$BOARD"
export EVAL_DTYPE=bf16

"$PY" -u ops/train/_v31_anchor_router_train.py \
  --v30-dir "$V30" --out "$V31/v31b_auxfree_router.pt" \
  --steps 6000 --batch 4 --seq 2048 --lr 1e-3 --warmup 100 \
  --log-every 100 --save-every 1000 --seed 20261228 --init-bias -2.0 \
  --auxfree-gamma 0.002 \
  > /root/_dl/v31b_train.log 2>&1
echo "[$(date '+%H:%M:%S')] V31b train rc=$?"

if [ -f "$V31/v31b_auxfree_router.pt" ]; then
  V31_ROUTER="$V31/v31b_auxfree_router.pt" "$PY" -u ops/eval/_v31_anchor_board_run.py \
    --ckpt "$V30" --out "$BOARD/v31b_auxfree_610v2.jsonl" --bench-version v2
  echo "[$(date '+%H:%M:%S')] V31b 610-v2 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v31b_auxfree_610v2.jsonl" \
    --name v31b_auxfree_v2 --repo . --bench-version v2 \
    > "$BOARD/v31b_auxfree_610v2_score.json"
  echo "[$(date '+%H:%M:%S')] V31b 610-v2 score rc=$?"
else
  echo "[$(date '+%H:%M:%S')] V31b missing checkpoint"
fi
echo "V31B_AUXFREE_DONE $(date '+%F %T')"
