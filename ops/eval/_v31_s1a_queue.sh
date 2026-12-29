#!/bin/bash
# V31a S1a queue: after S0, run anchor-only baseline, train anchor+top-1
# residual router, evaluate 610-v2.  Single GPU; no other queue may run.
set -u
LOG=/root/_dl/v31_s1a.log
exec >> "$LOG" 2>&1
echo "=== V31 S1a waiter start $(date '+%F %T') ==="
while pgrep -f '[o]ps/eval/_v31_s0_mlp_diag.sh' >/dev/null; do sleep 20; done
echo "=== S0 finished; V31 S1a start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
V30=/root/autodl-tmp/moe_v30/router
BOARD=/root/autodl-tmp/eval/board
V31=/root/autodl-tmp/v31
mkdir -p "$BOARD" "$V31"

echo "[$(date '+%H:%M:%S')] anchor-only smoke (limit 3)"
V31_ANCHOR_ONLY=1 "$PY" -u ops/eval/_v31_anchor_board_run.py --ckpt "$V30" \
  --out "$V31/anchor_only_smoke.jsonl" --bench-version v2 --limit 3
echo "[$(date '+%H:%M:%S')] anchor-only smoke rc=$?"

echo "[$(date '+%H:%M:%S')] anchor-only 610-v2 start"
V31_ANCHOR_ONLY=1 "$PY" -u ops/eval/_v31_anchor_board_run.py --ckpt "$V30" \
  --out "$BOARD/v31a_anchor_only_610v2.jsonl" --bench-version v2
echo "[$(date '+%H:%M:%S')] anchor-only 610-v2 run rc=$?"
"$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v31a_anchor_only_610v2.jsonl" \
  --name v31a_anchor_only_v2 --repo . --bench-version v2 \
  > "$BOARD/v31a_anchor_only_610v2_score.json"
echo "[$(date '+%H:%M:%S')] anchor-only 610-v2 score rc=$?"

echo "[$(date '+%H:%M:%S')] S1a router training start"
"$PY" -u ops/train/_v31_anchor_router_train.py \
  --v30-dir "$V30" --out "$V31/v31a_router.pt" \
  --steps 6000 --batch 4 --seq 2048 --lr 1e-3 --warmup 100 \
  --log-every 100 --save-every 1000 --seed 20261228 --init-bias -2.0 \
  > /root/_dl/v31a_train.log 2>&1
echo "[$(date '+%H:%M:%S')] S1a train rc=$?"

if [ -f "$V31/v31a_router.pt" ]; then
  echo "[$(date '+%H:%M:%S')] S1a 610-v2 start"
  V31_ROUTER="$V31/v31a_router.pt" "$PY" -u ops/eval/_v31_anchor_board_run.py --ckpt "$V30" \
    --out "$BOARD/v31a_610v2.jsonl" --bench-version v2
  echo "[$(date '+%H:%M:%S')] S1a 610-v2 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v31a_610v2.jsonl" \
    --name v31a_v2 --repo . --bench-version v2 \
    > "$BOARD/v31a_610v2_score.json"
  echo "[$(date '+%H:%M:%S')] S1a 610-v2 score rc=$?"
else
  echo "[$(date '+%H:%M:%S')] missing $V31/v31a_router.pt"
fi
echo "V31_S1A_DONE $(date '+%F %T')"
