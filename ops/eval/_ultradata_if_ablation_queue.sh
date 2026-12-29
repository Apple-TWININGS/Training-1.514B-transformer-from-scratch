#!/bin/bash
# UltraData-SFT-2605 IF-subset SFT ablation (pilot) on 002.
# Waits until the 4h external, long-budget and arithmetic queues have finished
# (one GPU: never concurrent).  Then:
#   0. baseline SFT-10.2 final: external small panels (CMMLU-150, IFEval-150, GSM8K-100)
#   1. control: 30k-row replay-only mix, 1,200 steps from SFT-10.2 final
#   2. arm    : same 30k-row budget, 9,308 UltraData IF rows replace replay rows
#   3. each trained arm is scored on 610-v3 (rules), CMMLU-150, IFEval-150, GSM8K-100
# Training settings match the V38 SFT arm: packed 1x4096, lr 3e-7, warmup 80, seed 1337.
set -u
LOG=/root/_dl/ultradata_if_ablation.log
exec >> "$LOG" 2>&1
echo "=== ultradata if ablation waiter start $(date '+%F %T') ==="
while pgrep -f '[o]ps/eval/_full_external_4h.sh' >/dev/null \
   || pgrep -f '[o]ps/eval/_longbudget_gsm_queue.sh' >/dev/null \
   || pgrep -f '[o]ps/eval/_arith_external_queue.sh' >/dev/null; do
  sleep 60
done
echo "=== existing GPU queues gone; ultradata if ablation start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
G=/root/autodl-tmp/quality_new_experts
EV=/root/autodl-tmp/eval/ultradata_if
BASE=/root/autodl-tmp/ckpt_sft_v102_full.pt
CTRL_MIX=$G/ultradata_if_control_mix.jsonl
ARM_MIX=$G/ultradata_if_arm_mix.jsonl
CTRL_CKPT=$G/ultradata_if_control.pt
ARM_CKPT=$G/ultradata_if_arm.pt
mkdir -p "$EV" /root/autodl-tmp/eval/board
if [ ! -s "$CTRL_MIX" ] || [ ! -s "$ARM_MIX" ]; then
  "$PY" -u ops/sft/_build_ultradata_if_mix.py \
    --ultradata /root/autodl-tmp/ultradata_sft2605/ultradata_if_no_think_clean.jsonl
fi
wc -l "$CTRL_MIX" "$ARM_MIX"

eval_external () {
  name="$1"; ckpt="$2"
  "$PY" -u ops/eval/_external_small_run.py --ckpt "$ckpt" --name "$name" \
    --data-dir docs/bench/external_small --out-dir "$EV" --which both --resume
  echo "[$(date '+%H:%M:%S')] $name external small rc=$?"
  "$PY" -u ops/eval/_score_external_small.py --run-dir "$EV" --name "$name" \
    --data-dir docs/bench/external_small
  echo "[$(date '+%H:%M:%S')] $name external small score rc=$?"
  "$PY" -u ops/eval/_external_gsm_run.py --ckpt "$ckpt" --name "$name" \
    --out-dir "$EV" --data docs/bench/external_small/gsm8k_100.jsonl --resume
  echo "[$(date '+%H:%M:%S')] $name gsm100 rc=$?"
}

eval_board610v3 () {
  name="$1"; ckpt="$2"
  "$PY" -u ops/eval/_board610_run.py --ckpt "$ckpt" \
    --out /root/autodl-tmp/eval/board/${name}_610v3.jsonl --bench-version v3
  echo "[$(date '+%H:%M:%S')] $name 610v3 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py \
    --answers /root/autodl-tmp/eval/board/${name}_610v3.jsonl \
    --name "${name}_v3" --repo . --bench-version v3 \
    > /root/autodl-tmp/eval/board/${name}_610v3_score.json
  echo "[$(date '+%H:%M:%S')] $name 610v3 score rc=$?"
}

echo "[$(date '+%H:%M:%S')] baseline SFT-10.2 external small start"
eval_external sft102_baseline "$BASE"

for arm in control arm; do
  if [ "$arm" = control ]; then mix="$CTRL_MIX"; out="$CTRL_CKPT"; name=ultradata_if_control
  else mix="$ARM_MIX"; out="$ARM_CKPT"; name=ultradata_if_arm; fi
  echo "[$(date '+%H:%M:%S')] $name train start"
  "$PY" -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$mix" --out "$out" \
    --steps 1200 --pack 1 --batch 1 --seq 4096 --lr 3e-7 --warmup 80 \
    --log-every 100 --save-every 1200 --no-replacement --seed 1337 \
    > /root/_dl/train_${name}.log 2>&1
  echo "[$(date '+%H:%M:%S')] $name train rc=$?"
  if [ -f "$out" ]; then
    eval_board610v3 "$name" "$out"
    eval_external "$name" "$out"
  else
    echo "[$(date '+%H:%M:%S')] $name missing checkpoint $out"
  fi
done
echo "ULTRADATA_IF_ABLATION_DONE $(date '+%F %T')"
