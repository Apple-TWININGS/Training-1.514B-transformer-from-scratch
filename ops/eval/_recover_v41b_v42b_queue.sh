#!/bin/bash
# Recovery queue (2026-12-30): retrain stronger replacements for the two deleted
# V39 specialists that matter most:
#   V41b  translation  (target: beat V39 mt_en WMT COMET 0.7192; ideally DPO2 0.7385)
#   V42b  GSM/OMI      (target: beat V39 math_cot GSM100 15/100 and V42 16/100)
# Runs after the Qwen comfort queue so the GPU is free.
set -u
LOG=/root/_dl/recover_v41b_v42b.log
exec >> "$LOG" 2>&1
echo "=== recover V41b/V42b queue start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
G=/root/autodl-tmp/quality_new_experts
BOARD=/root/autodl-tmp/eval/board
WMT=/root/autodl-tmp/eval/wmt23
EV41=/root/autodl-tmp/eval/v41b
EV42=/root/autodl-tmp/eval/v42b
mkdir -p "$BOARD" "$WMT" "$EV41" "$EV42"
export EVAL_DTYPE=bf16

# wait for Qwen comfort queue (writes QWEN_COMFORT_ALL_DONE)
t0=$(date +%s)
while ! grep -q 'QWEN_COMFORT_ALL_DONE' /root/_dl/qwen_clean_v2_queue.log 2>/dev/null; do
  if [ $(( $(date +%s) - t0 )) -gt 10800 ]; then echo "qwen wait timeout"; break; fi
  sleep 30
done

# ---------------- V41b: pure translation from V33-DPO2 ----------------
INIT=/root/autodl-tmp/experts_v23/reasoning_v33_mt_dpo2.pt
CKPT=/root/autodl-tmp/experts_v23/reasoning_v41b_mt_pure.pt
echo "[$(date '+%T')] V41b train start init=$INIT"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$INIT" --sft "$G/v41/v41b_mt_pure_mix.jsonl" \
  --out "$CKPT" --steps 1200 --pack 1 --batch 1 --seq 4096 --lr 2e-7 --warmup 80 \
  --log-every 100 --save-every 1200 --no-replacement --seed 1337 \
  > /root/_dl/train_v41b_mt_pure.log 2>&1
echo "[$(date '+%T')] V41b train rc=$?"
if [ -f "$CKPT" ]; then
  "$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" --out "$BOARD/v41b_mt_pure_610v3en.jsonl" --bench-version v3en
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v41b_mt_pure_610v3en.jsonl" --name v41b_mt_pure_v3en --repo . --bench-version v3en > "$BOARD/v41b_mt_pure_610v3en_score.json"
  echo "[$(date '+%T')] V41b 610v3en done"
  "$PY" -u ops/eval/_eval_wmt23_translation.py --ckpt "$CKPT" --data-dir "$G/mt_v33/src/wmt23" --out "$WMT/v41b_mt_pure.jsonl" --n 100 --max-new 160
  echo "[$(date '+%T')] V41b WMT run rc=$?"
  "$PY" -u - <<'EOF'
import json
rows=[json.loads(l) for l in open("/root/autodl-tmp/eval/wmt23/v41b_mt_pure.jsonl",encoding="utf-8") if l.strip()]
empty=[r for r in rows if not str(r.get("hyp","")).strip()]
print(f"V41b_WMT_EMPTY {len(empty)}/{len(rows)}",flush=True)
EOF
  HYPARGS=("$WMT/v41b_mt_pure.jsonl")
  [ -f "$WMT/v33_mt_dpo2.jsonl" ] && HYPARGS+=("$WMT/v33_mt_dpo2.jsonl")
  [ -f "$WMT/v41_mt_en_clean.jsonl" ] && HYPARGS+=("$WMT/v41_mt_en_clean.jsonl")
  [ -f "$WMT/v39_mt_en.jsonl" ] && HYPARGS+=("$WMT/v39_mt_en.jsonl")
  HF_ENDPOINT=https://hf-mirror.com /root/autodl-tmp/comet_venv/bin/python -u ops/eval/_score_wmt23.py \
    --hyps "${HYPARGS[@]}" --model-dir /root/autodl-tmp/models/comet --out "$EV41/wmt23_v41b_mt_pure_scores.json"
  echo "[$(date '+%T')] V41b WMT COMET rc=$?"
fi
echo "V41B_MT_DONE $(date '+%F %T')"

# ---------------- V42b: 200k OMI GSM-heavy domain + replay ----------------
# wait for the mix builder
t0=$(date +%s)
while [ ! -f "$G/v42b/v42b_omi_gsm_mix.jsonl" ]; do
  if [ $(( $(date +%s) - t0 )) -gt 3600 ]; then echo "v42b mix wait timeout"; break; fi
  sleep 30
done
INIT42=/root/autodl-tmp/experts_v23/reasoning_v42_gsm_v27style.pt
CKPT42=/root/autodl-tmp/experts_v23/reasoning_v42b_omi_gsm.pt
echo "[$(date '+%T')] V42b train start init=$INIT42 mix=$G/v42b/v42b_omi_gsm_mix.jsonl"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$INIT42" --sft "$G/v42b/v42b_omi_gsm_mix.jsonl" \
  --out "$CKPT42" --steps 6000 --pack 1 --batch 1 --seq 4096 --lr 2e-7 --warmup 100 \
  --log-every 100 --save-every 3000 --no-replacement --seed 1337 \
  > /root/_dl/train_v42b_omi_gsm.log 2>&1
echo "[$(date '+%T')] V42b train rc=$?"
if [ -f "$CKPT42" ]; then
  "$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT42" --out "$BOARD/v42b_omi_gsm_610v3en.jsonl" --bench-version v3en
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v42b_omi_gsm_610v3en.jsonl" --name v42b_omi_gsm_v3en --repo . --bench-version v3en > "$BOARD/v42b_omi_gsm_610v3en_score.json"
  echo "[$(date '+%T')] V42b 610v3en done"
  "$PY" -u ops/eval/_external_gsm_run.py --ckpt "$CKPT42" --name v42b_omi_gsm_100 --out-dir "$EV42" --data docs/bench/external_small/gsm8k_100.jsonl --max-new 320 --resume
  echo "[$(date '+%T')] V42b GSM100 rc=$?"
  "$PY" -u ops/eval/_external_gsm_run.py --ckpt "$CKPT42" --name v42b_omi_gsm_1319 --out-dir "$EV42" --data docs/bench/external_full/gsm8k_1319.jsonl --max-new 320 --resume
  echo "[$(date '+%T')] V42b GSM1319 rc=$?"
fi
echo "V42B_OMI_DONE $(date '+%F %T')"
echo "RECOVER_V41B_V42B_DONE $(date '+%F %T')"
