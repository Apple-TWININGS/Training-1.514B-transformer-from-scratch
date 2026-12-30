#!/bin/bash
# V42-GSM: dedicated GSM8K/word-problem SFT arm (raw base).
# Mix: unique GSM8K EN/CN train + UltraData Math think, wrapped 问/答, 28% replay;
# 32,292 rows / 5.59M tokens; 4,000 steps (~2.93 epochs at 1x4096).
# Runs after V41 math+tool queue (mt_en/aux-free were deferred to prioritize GSM).
set -u
LOG=/root/_dl/v42_gsm_sft.log
exec >> "$LOG" 2>&1
echo "=== V42 GSM SFT queue start $(date '+%F %T') ==="
while pgrep -f '[o]ps/eval/_v41_math_tool_queue.sh' >/dev/null; do
  sleep 60
done
echo "=== V41 math+tool gone; V42 GSM start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt_a3/latest.pt
M=/root/autodl-tmp/quality_new_experts/v42
BOARD=/root/autodl-tmp/eval/board
EV=/root/autodl-tmp/eval/v42
CKPT=/root/autodl-tmp/experts_v23/reasoning_v42_gsm_v27style.pt
mkdir -p "$EV" "$BOARD"
export EVAL_DTYPE=bf16
[ -f "$M/v42_gsm_mix.jsonl" ] || { echo "missing v42_gsm_mix.jsonl"; exit 1; }

echo "[$(date '+%H:%M:%S')] raw-base GSM100 baseline start (max-new 320)"
"$PY" -u ops/eval/_external_gsm_run.py --ckpt "$BASE" --name v42_rawbase_gsm100 \
  --out-dir "$EV" --data docs/bench/external_small/gsm8k_100.jsonl --max-new 320 --resume
echo "[$(date '+%H:%M:%S')] raw-base GSM100 baseline rc=$?"

echo "[$(date '+%H:%M:%S')] v42_gsm_v27style train start (raw base, 4000 steps)"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$M/v42_gsm_mix.jsonl" \
  --out "$CKPT" --steps 4000 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 150 \
  --log-every 100 --save-every 4000 --no-replacement --seed 1337 \
  > /root/_dl/train_v42_gsm_v27style.log 2>&1
echo "[$(date '+%H:%M:%S')] v42_gsm_v27style train rc=$?"

if [ -f "$CKPT" ]; then
  "$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" \
    --out "$BOARD/v42_gsm_v27style_610v3en.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] v42_gsm v3en run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v42_gsm_v27style_610v3en.jsonl" \
    --name "v42_gsm_v27style_v3en" --repo . --bench-version v3en \
    > "$BOARD/v42_gsm_v27style_610v3en_score.json"
  echo "[$(date '+%H:%M:%S')] v42_gsm v3en score rc=$?"
  "$PY" -u ops/eval/_external_gsm_run.py --ckpt "$CKPT" --name v42_gsm_v27style_100 \
    --out-dir "$EV" --data docs/bench/external_small/gsm8k_100.jsonl --max-new 320 --resume
  echo "[$(date '+%H:%M:%S')] v42_gsm GSM100 rc=$?"
  "$PY" -u ops/eval/_external_gsm_run.py --ckpt "$CKPT" --name v42_gsm_v27style_1319 \
    --out-dir "$EV" --data docs/bench/external_full/gsm8k_1319.jsonl --max-new 320 --resume
  echo "[$(date '+%H:%M:%S')] v42_gsm GSM1319 rc=$?"
else
  echo "[$(date '+%H:%M:%S')] v42_gsm missing checkpoint"
fi
echo "V42_GSM_SFT_DONE $(date '+%F %T')"
