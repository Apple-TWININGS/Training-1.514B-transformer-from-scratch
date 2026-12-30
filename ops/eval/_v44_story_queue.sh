#!/bin/bash
# V44 story arm: raw-233k base, V27-2x style full-parameter SFT.
# Data: /root/autodl-tmp/sft_v20_extra/v44_story_mix.jsonl (built by story-data).
# Recipe: lr 1e-6, warmup 150, pack 1x4096, batch 1, no replacement, seed 1337.
# Starts after V45 so the story arm gets the GPU before the second MoE (V46);
# V46 then waits for V44a to finish.
set -u
LOG=/root/_dl/v44_story.log
exec >> "$LOG" 2>&1
echo "=== V44 story queue start $(date '+%F %T') ==="
t0=$(date +%s)
while ! grep -q 'V45_SOUP6_DONE' /root/_dl/v45_soup6.log 2>/dev/null; do
  now=$(date +%s)
  if [ $((now - t0)) -gt 21600 ]; then echo "wait timeout after 6h"; break; fi
  sleep 60
done
echo "=== V45 done (or timeout); V44 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt_a3/latest.pt
MIX=/root/autodl-tmp/sft_v20_extra/v44_story_mix.jsonl
CKPT=/root/autodl-tmp/experts_v23/reasoning_v44_story.pt
BOARD=/root/autodl-tmp/eval/board
STORY=/root/autodl-tmp/eval/story
STEPS=${STEPS:-3750}
mkdir -p "$BOARD" "$STORY"
export EVAL_DTYPE=bf16

if [ ! -f "$MIX" ]; then
  echo "[$(date '+%H:%M:%S')] missing V44 mix $MIX"
  echo "V44_STORY_DONE $(date '+%F %T')"
  exit 0
fi

echo "[$(date '+%H:%M:%S')] V44 train start steps=$STEPS mix=$MIX"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$MIX" \
  --out "$CKPT" --steps "$STEPS" --pack 1 --batch 1 --seq 4096 \
  --lr 1e-6 --warmup 150 --log-every 100 --save-every "$STEPS" \
  --no-replacement --seed 1337 \
  > /root/_dl/train_v44_story.log 2>&1
echo "[$(date '+%H:%M:%S')] V44 train rc=$? steps=$STEPS"

if [ -f "$CKPT" ]; then
  "$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" \
    --out "$BOARD/v44_story_610v3en.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] V44 610v3en run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v44_story_610v3en.jsonl" \
    --name v44_story_v3en --repo . --bench-version v3en \
    > "$BOARD/v44_story_610v3en_score.json"
  echo "[$(date '+%H:%M:%S')] V44 610v3en score rc=$?"
  "$PY" -u ops/eval/_story_probe_generic.py --ckpt "$CKPT" --name v44_story \
    --out-dir "$STORY"
  echo "[$(date '+%H:%M:%S')] V44 story probes rc=$?"
else
  echo "[$(date '+%H:%M:%S')] V44 missing checkpoint"
fi
echo "V44_STORY_DONE $(date '+%F %T')"
