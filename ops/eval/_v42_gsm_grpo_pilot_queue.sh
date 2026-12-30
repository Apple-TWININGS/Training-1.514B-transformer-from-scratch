#!/bin/bash
# V42-GSM GRPO pilot — NOT auto-started. Run only after:
#   1) V42 SFT is clearly above raw-base on GSM8K-100 (and not collapsed);
#   2) gsm_probe_mixed.jsonl has enough unique mixed prompts (0 < n_ok < group).
# Uses SFT checkpoint as both policy and KL reference (beta=0.04), one pass over
# unique train prompts (no repeated epochs); no reward model / LLM judge.
set -u
LOG=/root/_dl/v42_gsm_grpo.log
exec >> "$LOG" 2>&1
echo "=== V42 GSM GRPO pilot start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
INIT=/root/autodl-tmp/experts_v23/reasoning_v42_gsm_v27style.pt
POOL=${POOL:-/root/autodl-tmp/quality_new_experts/v42/gsm_probe_mixed.jsonl}
OUT=${OUT:-/root/autodl-tmp/experts_v23/reasoning_v42_gsm_grpo.pt}
STEPS=${STEPS:-150}
PROMPTS=${PROMPTS:-4}
GROUP=${GROUP:-8}
MAXNEW=${MAXNEW:-320}
LR=${LR:-1e-6}
KL=${KL:-0.04}
MINPOOL=${MINPOOL:-100}
FULL=${FULL:-0}
export EVAL_DTYPE=bf16
[ -f "$INIT" ] || { echo "missing $INIT"; exit 1; }
[ -f "$POOL" ] || { echo "missing $POOL"; exit 1; }
NPOOL=$("$PY" -c "import sys;print(sum(1 for l in open(sys.argv[1],encoding='utf-8') if l.strip()))" "$POOL")
echo "pool rows=$NPOOL · requested steps=$STEPS · prompts/step=$PROMPTS · group=$GROUP · max-new=$MAXNEW · lr=$LR · kl=$KL · full=$FULL"
if [ "$NPOOL" -lt "$MINPOOL" ]; then
  echo "WARN mixed pool $NPOOL < MINPOOL $MINPOOL; skip GRPO (probe signal too small)"
  exit 3
fi
if [ "$NPOOL" -lt $((STEPS * PROMPTS)) ]; then
  STEPS=$((NPOOL / PROMPTS))
  echo "WARN pool < requested steps*prompts; shrink STEPS to $STEPS to keep one pass over unique prompts"
fi
if [ "$STEPS" -lt 20 ]; then
  echo "WARN one-pass STEPS $STEPS < 20; skip GRPO"
  exit 3
fi
"$PY" -u ops/train/_grpo.py --init "$INIT" --ref "$INIT" --pool "$POOL" --out "$OUT" \
  --steps "$STEPS" --prompts "$PROMPTS" --group "$GROUP" --max-new "$MAXNEW" \
  --lr "$LR" --warmup 10 --kl "$KL" --clip 0.2 --temp 0.9 --top-p 0.95 \
  --micro-batch 2 --reward-module ops/train/_rl_reward_gsm.py \
  --log-every 10 --save-every 50
RC=$?
echo "[$(date '+%H:%M:%S')] grpo train rc=$RC"

BOARD=/root/autodl-tmp/eval/board
EV=/root/autodl-tmp/eval/v42
if [ -f "$OUT" ]; then
  "$PY" -u ops/eval/_board610_run.py --ckpt "$OUT" \
    --out "$BOARD/v42_gsm_grpo_610v3en.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] grpo 610v3en run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v42_gsm_grpo_610v3en.jsonl" \
    --name "v42_gsm_grpo_v3en" --repo . --bench-version v3en \
    > "$BOARD/v42_gsm_grpo_610v3en_score.json"
  echo "[$(date '+%H:%M:%S')] grpo 610v3en score rc=$?"
  "$PY" -u ops/eval/_external_gsm_run.py --ckpt "$OUT" --name v42_gsm_grpo_100 \
    --out-dir "$EV" --data docs/bench/external_small/gsm8k_100.jsonl --max-new "$MAXNEW" --resume
  echo "[$(date '+%H:%M:%S')] grpo GSM100 rc=$?"
  if [ "${FULL:-0}" = "1" ]; then
    "$PY" -u ops/eval/_external_gsm_run.py --ckpt "$OUT" --name v42_gsm_grpo_1319 \
      --out-dir "$EV" --data docs/bench/external_full/gsm8k_1319.jsonl --max-new "$MAXNEW" --resume
    echo "[$(date '+%H:%M:%S')] grpo GSM1319 rc=$?"
  else
    echo "[$(date '+%H:%M:%S')] FULL=0: skip full GSM1319 for pilot; rerun with FULL=1 after GSM100 signal"
  fi
else
  echo "missing grpo checkpoint $OUT"
fi
echo "V42_GSM_GRPO_DONE $(date '+%F %T')"
