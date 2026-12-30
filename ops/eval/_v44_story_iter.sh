#!/bin/bash
# Generic V44 story iteration: wait for a marker, train from a chosen init on
# the audited v44_story_mix, then run story probes and (optionally) 610-v3en.
#
# Example (V44b from SFT-Soup, probe-only):
#   NAME=v44b INIT=/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt \
#   STEPS=2000 LR=3e-7 WARMUP=100 WAIT_MARKER=V44_STORY_DONE RUN610=0 \
#   nohup bash ops/eval/_v44_story_iter.sh >/dev/null 2>&1 &
set -u
NAME=${NAME:?set NAME}
INIT=${INIT:?set INIT}
STEPS=${STEPS:-2000}
LR=${LR:-3e-7}
WARMUP=${WARMUP:-100}
SEED=${SEED:-1337}
MIX=${MIX:-/root/autodl-tmp/sft_v20_extra/v44_story_mix.jsonl}
WAIT_LOG=${WAIT_LOG:-/root/_dl/v44_story.log}
WAIT_MARKER=${WAIT_MARKER:-V44_STORY_DONE}
RUN610=${RUN610:-1}
RUN_CREATIVE30=${RUN_CREATIVE30:-0}
LOG=/root/_dl/${NAME}.log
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
CKPT=/root/autodl-tmp/experts_v23/reasoning_${NAME}.pt
BOARD=/root/autodl-tmp/eval/board
STORY=/root/autodl-tmp/eval/story
mkdir -p "$BOARD" "$STORY"
export EVAL_DTYPE=bf16

echo "[$(date '+%H:%M:%S')] ${NAME} train init=$INIT steps=$STEPS lr=$LR warmup=$WARMUP"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$INIT" --sft "$MIX" \
  --out "$CKPT" --steps "$STEPS" --pack 1 --batch 1 --seq 4096 \
  --lr "$LR" --warmup "$WARMUP" --log-every 100 --save-every "$STEPS" \
  --no-replacement --seed "$SEED" \
  > "/root/_dl/train_${NAME}.log" 2>&1
echo "[$(date '+%H:%M:%S')] ${NAME} train rc=$?"

if [ -f "$CKPT" ]; then
  "$PY" -u ops/eval/_story_probe_generic.py --ckpt "$CKPT" --name "$NAME" --out-dir "$STORY"
  echo "[$(date '+%H:%M:%S')] ${NAME} story probes rc=$?"
  if [ "$RUN_CREATIVE30" = "1" ]; then
    "$PY" -u ops/eval/_creative30_run.py --ckpt "$CKPT" \
      --out "$BOARD/${NAME}_creative30.jsonl" --bench-version v3en
    echo "[$(date '+%H:%M:%S')] ${NAME} creative30 run rc=$?"
    "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/${NAME}_creative30.jsonl" \
      --name "${NAME}_creative30" --repo . --bench-version v3en \
      > "$BOARD/${NAME}_creative30_score.json"
    echo "[$(date '+%H:%M:%S')] ${NAME} creative30 score rc=$?"
  fi
  if [ "$RUN610" = "1" ]; then
    "$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" \
      --out "$BOARD/${NAME}_610v3en.jsonl" --bench-version v3en
    echo "[$(date '+%H:%M:%S')] ${NAME} 610v3en run rc=$?"
    "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/${NAME}_610v3en.jsonl" \
      --name "${NAME}_v3en" --repo . --bench-version v3en \
      > "$BOARD/${NAME}_610v3en_score.json"
    echo "[$(date '+%H:%M:%S')] ${NAME} 610v3en score rc=$?"
  fi
else
  echo "[$(date '+%H:%M:%S')] ${NAME} missing checkpoint"
fi
echo "${NAME^^}_DONE $(date '+%F %T')"
