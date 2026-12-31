#!/bin/bash
# V44d: complete short stories + consistent name dropout, fine-tuned from V44a.
# Also generates the 10 user-requested stories with sampling + repetition
# penalty (the standard 610/v7probe eval stays greedy for comparability).
set -u
LOG=/root/_dl/v44d.log
exec >> "$LOG" 2>&1
echo "=== V44d queue start $(date '+%F %T') ==="
t0=$(date +%s)
while ! grep -q 'V44C_EVAL_DONE' /root/_dl/v44c_eval.log 2>/dev/null; do
  now=$(date +%s)
  if [ $((now - t0)) -gt 21600 ]; then echo "wait timeout after 6h"; break; fi
  sleep 30
done
echo "=== V44c eval done (or timeout); V44d start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
INIT=/root/autodl-tmp/experts_v23/reasoning_v44_story.pt
MIX=/root/autodl-tmp/sft_v20_extra/v44d_mix.jsonl
CKPT=/root/autodl-tmp/experts_v23/reasoning_v44d.pt
BOARD=/root/autodl-tmp/eval/board
STORY=/root/autodl-tmp/eval/story
mkdir -p "$BOARD" "$STORY"
export EVAL_DTYPE=bf16
STEPS=${STEPS:-2000}
LR=${LR:-3e-7}
WARMUP=${WARMUP:-100}

echo "[$(date '+%H:%M:%S')] V44d train init=$INIT steps=$STEPS lr=$LR warmup=$WARMUP"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$INIT" --sft "$MIX" \
  --out "$CKPT" --steps "$STEPS" --pack 1 --batch 1 --seq 4096 \
  --lr "$LR" --warmup "$WARMUP" --log-every 100 --save-every "$STEPS" \
  --no-replacement --seed 1337 \
  > /root/_dl/train_v44d.log 2>&1
echo "[$(date '+%H:%M:%S')] V44d train rc=$?"

if [ -f "$CKPT" ]; then
  "$PY" -u ops/eval/_story_probe_generic.py --ckpt "$CKPT" --name v44d --out-dir "$STORY"
  echo "[$(date '+%H:%M:%S')] V44d story probes rc=$?"
  "$PY" -u ops/eval/_creative30_run.py --ckpt "$CKPT" \
    --out "$BOARD/v44d_creative30.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] V44d creative30 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v44d_creative30.jsonl" \
    --name v44d_creative30 --repo . --bench-version v3en \
    > "$BOARD/v44d_creative30_score.json"
  echo "[$(date '+%H:%M:%S')] V44d creative30 score rc=$?"
  echo "[$(date '+%H:%M:%S')] V44d 10-story sampled decode start"
  "$PY" -u ops/eval/_stories10_sampled.py --ckpt "$CKPT" \
    --out "$STORY/v44d_10stories_sampled.jsonl" \
    --max-new 1200 --temperature 0.8 --top-p 0.92 --repetition-penalty 1.1 --ban 4
  echo "[$(date '+%H:%M:%S')] V44d sampled 10 stories rc=$?"
else
  echo "[$(date '+%H:%M:%S')] V44d missing checkpoint"
fi
echo "V44D_DONE $(date '+%F %T')"
