#!/bin/bash
# V41b: retrain the translation arm after the empties audit.
# Changes vs V41 mt_en_clean:
#   * init = V33-DPO2 (already trained + DPO'd; 2/200 empties) instead of raw base
#   * pure translation domain: translation_v33 + V31 synthetic zh<->en + replay,
#     NO english_syn one-letter MCQ, NO English vocab/grammar/QA/patch
#   * 1200 steps (~0.56 epoch), lr 2e-7, warmup 80: a short calibration SFT,
#     not a full retrain from scratch.
# Evaluates 610-v3en, WMT23-200 (empty count + COMET), and compares to DPO2/V41/V39.
set -u
LOG=/root/_dl/v41b_mt_pure.log
exec >> "$LOG" 2>&1
echo "=== V41b mt pure queue start $(date '+%F %T') ==="
t0=$(date +%s)
while ! grep -q 'V45_TOP1_DONE' /root/_dl/v45_top1.log 2>/dev/null; do
  now=$(date +%s)
  if [ $((now - t0)) -gt 21600 ]; then echo "wait timeout after 6h"; break; fi
  sleep 60
done
echo "=== V45 top-1 done (or timeout); V41b start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
M=/root/autodl-tmp/quality_new_experts/v41
BOARD=/root/autodl-tmp/eval/board
EV=/root/autodl-tmp/eval/v41b
WMT=/root/autodl-tmp/eval/wmt23
G=/root/autodl-tmp/quality_new_experts
mkdir -p "$BOARD" "$EV" "$WMT"
export EVAL_DTYPE=bf16
INIT=/root/autodl-tmp/experts_v23/reasoning_v33_mt_dpo2.pt
CKPT=/root/autodl-tmp/experts_v23/reasoning_v41b_mt_pure.pt
STEPS=${STEPS:-1200}
LR=${LR:-2e-7}
WARMUP=${WARMUP:-80}

echo "[$(date '+%H:%M:%S')] V41b train init=$INIT steps=$STEPS lr=$LR warmup=$WARMUP"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$INIT" --sft "$M/v41b_mt_pure_mix.jsonl" \
  --out "$CKPT" --steps "$STEPS" --pack 1 --batch 1 --seq 4096 \
  --lr "$LR" --warmup "$WARMUP" --log-every 100 --save-every "$STEPS" \
  --no-replacement --seed 1337 \
  > /root/_dl/train_v41b_mt_pure.log 2>&1
echo "[$(date '+%H:%M:%S')] V41b train rc=$?"

if [ -f "$CKPT" ]; then
  "$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" \
    --out "$BOARD/v41b_mt_pure_610v3en.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] V41b 610v3en run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v41b_mt_pure_610v3en.jsonl" \
    --name "v41b_mt_pure_v3en" --repo . --bench-version v3en \
    > "$BOARD/v41b_mt_pure_610v3en_score.json"
  echo "[$(date '+%H:%M:%S')] V41b 610v3en score rc=$?"

  "$PY" -u ops/eval/_eval_wmt23_translation.py --ckpt "$CKPT" \
    --data-dir "$G/mt_v33/src/wmt23" --out "$WMT/v41b_mt_pure.jsonl" --n 100 --max-new 160
  echo "[$(date '+%H:%M:%S')] V41b WMT run rc=$?"
  "$PY" -u - <<'EOF'
import json
rows = [json.loads(l) for l in open("/root/autodl-tmp/eval/wmt23/v41b_mt_pure.jsonl", encoding="utf-8") if l.strip()]
empty = [r for r in rows if not str(r.get("hyp", "")).strip()]
print(f"V41b_WMT_EMPTY {len(empty)}/{len(rows)}", flush=True)
for d in sorted({r["direction"] for r in rows}):
    rr = [r for r in rows if r["direction"] == d]
    ee = [r for r in rr if not str(r.get("hyp", "")).strip()]
    print(f"  {d}: empty {len(ee)}/{len(rr)}", flush=True)
EOF
  HYPARGS=("$WMT/v41b_mt_pure.jsonl")
  [ -f "$WMT/v33_mt_dpo2.jsonl" ] && HYPARGS+=("$WMT/v33_mt_dpo2.jsonl")
  [ -f "$WMT/v41_mt_en_clean.jsonl" ] && HYPARGS+=("$WMT/v41_mt_en_clean.jsonl")
  [ -f "$WMT/v39_mt_en.jsonl" ] && HYPARGS+=("$WMT/v39_mt_en.jsonl")
  HF_ENDPOINT=https://hf-mirror.com /root/autodl-tmp/comet_venv/bin/python -u ops/eval/_score_wmt23.py \
    --hyps "${HYPARGS[@]}" --model-dir /root/autodl-tmp/models/comet \
    --out "$EV/wmt23_v41b_mt_pure_scores.json"
  echo "[$(date '+%H:%M:%S')] V41b WMT COMET rc=$?"
else
  echo "[$(date '+%H:%M:%S')] V41b missing checkpoint"
fi
echo "V41B_MT_DONE $(date '+%F %T')"
