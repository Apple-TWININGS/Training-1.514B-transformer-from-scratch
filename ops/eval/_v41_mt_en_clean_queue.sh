#!/bin/bash
# V41 mt_en: careful clean rebuild (no V31 English-v31 bulk, no physical repeats).
# Wait for V41 math+tool queue, then train from raw base on:
#   V33 real translation 1.34M + V31 business translation 5.0M +
#   V28 English 2.92M + V34 English patch (deduped) + 28% replay = 12.16M tokens.
# 3300 steps (~1.11 epoch), lr 1e-6, warmup 150.
set -u
LOG=/root/_dl/v41_mt_en_clean.log
exec >> "$LOG" 2>&1
echo "=== V41 mt_en clean queue start $(date '+%F %T') ==="
while pgrep -f '[o]ps/eval/_v41_math_tool_queue.sh' >/dev/null; do
  sleep 60
done
echo "=== V41 math+tool done; mt_en clean start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt_a3/latest.pt
M=/root/autodl-tmp/quality_new_experts/v41
BOARD=/root/autodl-tmp/eval/board
EV=/root/autodl-tmp/eval/v41
WMT=/root/autodl-tmp/eval/wmt23
G=/root/autodl-tmp/quality_new_experts
mkdir -p "$EV" "$BOARD" "$WMT"
export EVAL_DTYPE=bf16
CKPT=/root/autodl-tmp/experts_v23/reasoning_v41_mt_en_clean.pt

"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$M/v41_mt_en_clean_mix.jsonl" \
  --out "$CKPT" --steps 3300 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 150 \
  --log-every 100 --save-every 3300 --no-replacement --seed 1337 \
  > /root/_dl/train_v41_mt_en_clean.log 2>&1
echo "[$(date '+%H:%M:%S')] v41_mt_en_clean train rc=$?"

if [ -f "$CKPT" ]; then
  "$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" \
    --out "$BOARD/v41_mt_en_clean_610v3en.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] v41_mt_en_clean 610v3en run rc=$?"
  "$PY" -u ops/eval/_board610_score.py \
    --answers "$BOARD/v41_mt_en_clean_610v3en.jsonl" --name "v41_mt_en_clean_v3en" \
    --repo . --bench-version v3en > "$BOARD/v41_mt_en_clean_610v3en_score.json"
  echo "[$(date '+%H:%M:%S')] v41_mt_en_clean 610v3en score rc=$?"
  "$PY" -u ops/eval/_eval_wmt23_translation.py --ckpt "$CKPT" \
    --data-dir "$G/mt_v33/src/wmt23" --out "$WMT/v41_mt_en_clean.jsonl" --n 100 --max-new 160
  echo "[$(date '+%H:%M:%S')] v41_mt_en_clean WMT run rc=$?"
  HYPARGS=("$WMT/v41_mt_en_clean.jsonl")
  [ -f "$WMT/v33_mt_dpo2.jsonl" ] && HYPARGS+=("$WMT/v33_mt_dpo2.jsonl")
  [ -f "$WMT/v39_mt_en.jsonl" ] && HYPARGS+=("$WMT/v39_mt_en.jsonl")
  HF_ENDPOINT=https://hf-mirror.com /root/autodl-tmp/comet_venv/bin/python -u ops/eval/_score_wmt23.py \
    --hyps "${HYPARGS[@]}" --model-dir /root/autodl-tmp/models/comet \
    --out "$EV/wmt23_v41_mt_en_clean_scores.json"
  echo "[$(date '+%H:%M:%S')] v41_mt_en_clean WMT COMET rc=$?"
else
  echo "[$(date '+%H:%M:%S')] v41_mt_en_clean missing checkpoint"
fi
echo "V41_MT_EN_CLEAN_DONE $(date '+%F %T')"
