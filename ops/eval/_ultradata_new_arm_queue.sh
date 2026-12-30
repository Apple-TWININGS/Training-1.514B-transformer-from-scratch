#!/bin/bash
# Generic UltraData small-arm queue: 1,200 steps from SFT-10.2, 610-v3en,
# plus one external panel (ifeval for IF think, cmmlu for Chinese-general).
# Usage:
#   NAME=ultradata_if_think MIX=... WHICH=ifeval WAIT_LOG=... WAIT_MARKER=... \
#     nohup bash ops/eval/_ultradata_new_arm_queue.sh >/dev/null 2>&1 &
set -u
NAME=${NAME:?set NAME}
MIX=${MIX:?set MIX}
WHICH=${WHICH:?set WHICH}
WAIT_LOG=${WAIT_LOG:-/root/_dl/v46_soup_anchor.log}
WAIT_MARKER=${WAIT_MARKER:-V46_SOUPANCHOR_DONE}
STEPS=${STEPS:-1200}
LR=${LR:-3e-7}
WARMUP=${WARMUP:-80}
SEED=${SEED:-1337}
INIT=${INIT:-/root/autodl-tmp/ckpt_sft_v102_full.pt}
OUT=${OUT:-/root/autodl-tmp/quality_new_experts/${NAME}.pt}
LOG=/root/_dl/${NAME}.log
EV=/root/autodl-tmp/eval/${NAME}
BOARD=/root/autodl-tmp/eval/board
exec >> "$LOG" 2>&1
echo "=== ${NAME} queue start $(date '+%F %T') ==="
t0=$(date +%s)
while ! grep -q "$WAIT_MARKER" "$WAIT_LOG" 2>/dev/null; do
  now=$(date +%s)
  if [ $((now - t0)) -gt 21600 ]; then echo "wait timeout after 6h"; break; fi
  sleep 60
done
echo "=== wait marker $WAIT_MARKER seen (or timeout); ${NAME} start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
mkdir -p "$EV" "$BOARD"
export EVAL_DTYPE=bf16

echo "[$(date '+%H:%M:%S')] ${NAME} train start"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$INIT" --sft "$MIX" --out "$OUT" \
  --steps "$STEPS" --pack 1 --batch 1 --seq 4096 --lr "$LR" --warmup "$WARMUP" \
  --log-every 100 --save-every "$STEPS" --no-replacement --seed "$SEED" \
  > "/root/_dl/train_${NAME}.log" 2>&1
echo "[$(date '+%H:%M:%S')] ${NAME} train rc=$?"

if [ -f "$OUT" ]; then
  "$PY" -u ops/eval/_board610_run.py --ckpt "$OUT" \
    --out "$BOARD/${NAME}_610v3en.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] ${NAME} 610v3en run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/${NAME}_610v3en.jsonl" \
    --name "${NAME}_v3en" --repo . --bench-version v3en \
    > "$BOARD/${NAME}_610v3en_score.json"
  echo "[$(date '+%H:%M:%S')] ${NAME} 610v3en score rc=$?"
  "$PY" -u ops/eval/_external_small_run.py --ckpt "$OUT" --name "$NAME" \
    --data-dir docs/bench/external_small --out-dir "$EV" --which "$WHICH" --resume
  echo "[$(date '+%H:%M:%S')] ${NAME} ${WHICH} run rc=$?"
  "$PY" -u ops/eval/_score_one_external.py --run-dir "$EV" --name "$NAME" \
    --which "$WHICH" --data-dir docs/bench/external_small \
    --out "$EV/${NAME}_${WHICH}_score.json"
  echo "[$(date '+%H:%M:%S')] ${NAME} ${WHICH} score rc=$?"
else
  echo "[$(date '+%H:%M:%S')] ${NAME} missing checkpoint"
fi
echo "${NAME^^}_DONE $(date '+%F %T')"
