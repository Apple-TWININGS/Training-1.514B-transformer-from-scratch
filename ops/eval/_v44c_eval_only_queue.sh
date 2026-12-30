#!/bin/bash
# Evaluate V44c once its orphaned training process has saved the checkpoint.
# A duplicate V44c launch OOM'd after the first process was already running;
# the first process (PID 42009) is the valid long-heavy training run and has
# no live wrapper.  This waiter runs the story probes + creative30 for it.
set -u
LOG=/root/_dl/v44c_eval.log
exec >> "$LOG" 2>&1
echo "=== V44c eval-only waiter start $(date '+%F %T') ==="
t0=$(date +%s)
CKPT=/root/autodl-tmp/experts_v23/reasoning_v44c.pt
while [ ! -f "$CKPT" ]; do
  now=$(date +%s)
  if [ $((now - t0)) -gt 21600 ]; then echo "wait timeout after 6h"; break; fi
  sleep 20
done
if [ ! -f "$CKPT" ]; then echo "V44c missing checkpoint"; exit 1; fi
echo "=== V44c checkpoint found $(date '+%F %T'); start eval ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
STORY=/root/autodl-tmp/eval/story
BOARD=/root/autodl-tmp/eval/board
mkdir -p "$STORY" "$BOARD"
export EVAL_DTYPE=bf16
"$PY" -u ops/eval/_story_probe_generic.py --ckpt "$CKPT" --name v44c --out-dir "$STORY"
echo "[$(date '+%H:%M:%S')] V44c story probes rc=$?"
"$PY" -u ops/eval/_creative30_run.py --ckpt "$CKPT" --out "$BOARD/v44c_creative30.jsonl" --bench-version v3en
echo "[$(date '+%H:%M:%S')] V44c creative30 run rc=$?"
"$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v44c_creative30.jsonl" \
  --name v44c_creative30 --repo . --bench-version v3en \
  > "$BOARD/v44c_creative30_score.json"
echo "[$(date '+%H:%M:%S')] V44c creative30 score rc=$?"
echo "V44C_EVAL_DONE $(date '+%F %T')"
