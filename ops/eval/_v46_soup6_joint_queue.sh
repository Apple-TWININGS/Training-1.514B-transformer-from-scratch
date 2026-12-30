#!/bin/bash
# V46 SoupMoE-joint: second of two new MoE attempts (2026-12-30).
#
# Starts from V45's trained 6-expert router and applies the V23-style low-LR
# partial joint fine-tune: all attention projections + QK-norm + last 4 layers
# + routers are trainable; the remaining frozen weights stay at their V45 values.
# This tests whether attention-side adaptation unlocks residual expert gains
# that the router-only V45 could not realize.
set -u
LOG=/root/_dl/v46_soup6_joint.log
exec >> "$LOG" 2>&1
echo "=== V46 SoupMoE-joint queue start $(date '+%F %T') ==="
t0=$(date +%s)
while ! grep -q 'V45_SOUP6_DONE' /root/_dl/v45_soup6.log 2>/dev/null; do
  now=$(date +%s)
  if [ $((now - t0)) -gt 21600 ]; then echo "wait timeout after 6h"; break; fi
  sleep 60
done
echo "=== V45 done (or timeout); V46 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
M=/root/autodl-tmp/moe_v45_soup6
OUT=/root/autodl-tmp/moe_v46_soup6_joint
BOARD=/root/autodl-tmp/eval/board
mkdir -p "$BOARD"
export EVAL_DTYPE=bf16

"$PY" -u ops/train/_train_moe_joint_v23.py \
  --init "$M/router" --out "$OUT" --router-dir "$M" \
  --data /root/autodl-tmp/sft_v20_extra/router_mix_v23.jsonl --tok "$TOK" \
  --unfreeze-attn --unfreeze-last-layers 4 \
  --steps 2000 --batch 1 --seq 2048 --lr 1e-6 --router-lr 1e-4 --warmup 50 \
  --log-every 100 --seed 20261228 --aux-coef 0.02 \
  > /root/_dl/train_v46_soup6_joint.log 2>&1
echo "[$(date '+%H:%M:%S')] V46 joint train rc=$?"

if [ -f "$OUT/config.json" ]; then
  "$PY" -u ops/eval/_moe_board_run.py --ckpt "$OUT" \
    --out "$BOARD/v46_soup6_joint_610v3en.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] V46 610v3en run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v46_soup6_joint_610v3en.jsonl" \
    --name v46_soup6_joint_v3en --repo . --bench-version v3en \
    > "$BOARD/v46_soup6_joint_610v3en_score.json"
  echo "[$(date '+%H:%M:%S')] V46 610v3en score rc=$?"
else
  echo "[$(date '+%H:%M:%S')] V46 missing joint checkpoint"
fi
echo "V46_JOINT_DONE $(date '+%F %T')"
