#!/bin/bash
# V41: V27-2x-scale raw-base experts (math, tool/code, translation+English).
# The thin V40 base-init run was stopped by user direction; V41 uses 18-27M
# token mixes and 4500-6500 steps (~1 epoch), like V27-2x.
# Primary board: 610-v3en (610 items; the 6 Indonesian translation items are
# replaced by English items via docs/bench/translation_en_replace6.jsonl).
set -u
LOG=/root/_dl/v41_experts.log
exec >> "$LOG" 2>&1
echo "=== V41 V27-2x-style raw-base experts start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
BASE=/root/autodl-tmp/ckpt_a3/latest.pt
G=/root/autodl-tmp/quality_new_experts
M=$G/v41
BOARD=/root/autodl-tmp/eval/board
EV=/root/autodl-tmp/eval/v41
WMT=/root/autodl-tmp/eval/wmt23
mkdir -p "$EV" "$BOARD" "$WMT"
export EVAL_DTYPE=bf16
[ -f "$BASE" ] || { echo "missing raw base $BASE"; exit 1; }

eval_board () {
  name="$1"; ckpt="$2"
  "$PY" -u ops/eval/_board610_run.py --ckpt "$ckpt" \
    --out "$BOARD/${name}_610v3en.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] $name 610v3en run rc=$?"
  "$PY" -u ops/eval/_board610_score.py \
    --answers "$BOARD/${name}_610v3en.jsonl" --name "${name}_v3en" --repo . --bench-version v3en \
    > "$BOARD/${name}_610v3en_score.json"
  echo "[$(date '+%H:%M:%S')] $name 610v3en score rc=$?"
}

# ---- 1) math: V27-2x mix + UltraData Math think; 18.0M tokens, 4500 steps
CKPT_MATH=/root/autodl-tmp/experts_v23/reasoning_v41_math_v27style.pt
echo "[$(date '+%H:%M:%S')] v41_math_v27style train start (raw base, 4500 steps)"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$M/v41_math_mix.jsonl" \
  --out "$CKPT_MATH" --steps 4500 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 150 \
  --log-every 100 --save-every 4500 --no-replacement --seed 1337 \
  > /root/_dl/train_v41_math_v27style.log 2>&1
echo "[$(date '+%H:%M:%S')] v41_math_v27style train rc=$?"
if [ -f "$CKPT_MATH" ]; then
  eval_board v41_math_v27style "$CKPT_MATH"
  "$PY" -u ops/eval/_external_gsm_run.py --ckpt "$CKPT_MATH" --name v41_math_v27style \
    --out-dir "$EV" --data docs/bench/external_small/gsm8k_100.jsonl --resume
  echo "[$(date '+%H:%M:%S')] v41_math_v27style gsm100 rc=$?"
  "$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT_MATH" --tok "$TOK" \
    --data /root/autodl-tmp/eval/arith_holdout_200.jsonl \
    --out "$EV/v41_math_v27style_arith_holdout.json" --name v41_math_v27style --ban 0
  echo "[$(date '+%H:%M:%S')] v41_math_v27style arith rc=$?"
  "$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT_MATH" --tok "$TOK" \
    --data /root/autodl-tmp/eval/math_extra_holdout_v31.jsonl \
    --out "$EV/v41_math_v27style_math_extra_holdout.json" --name v41_math_v27style --ban 0
  echo "[$(date '+%H:%M:%S')] v41_math_v27style math_extra rc=$?"
else
  echo "[$(date '+%H:%M:%S')] v41_math_v27style missing checkpoint"
fi

# ---- 2) tool/code: full V32 mix + UltraData Code think; 26.7M tokens, 6500 steps
CKPT_TOOL=/root/autodl-tmp/experts_v23/reasoning_v41_tool_v27style.pt
echo "[$(date '+%H:%M:%S')] v41_tool_v27style train start (raw base, 6500 steps)"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$M/v41_tool_code_mix.jsonl" \
  --out "$CKPT_TOOL" --steps 6500 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 150 \
  --log-every 100 --save-every 6500 --no-replacement --seed 1337 \
  > /root/_dl/train_v41_tool_v27style.log 2>&1
echo "[$(date '+%H:%M:%S')] v41_tool_v27style train rc=$?"
if [ -f "$CKPT_TOOL" ]; then
  eval_board v41_tool_v27style "$CKPT_TOOL"
  "$PY" -u ops/eval/_mbpp_bfcl_ext.py --task bfcl --out "$EV/v41_tool_v27style_bfcl400.jsonl" \
    --ckpt "$CKPT_TOOL" --data-dir /root/autodl-tmp/external_mbpp_bfcl/data \
    --dtype bf16 --max-new 160 --variant plain
  echo "[$(date '+%H:%M:%S')] v41_tool_v27style bfcl400 rc=$?"
  "$PY" - <<'PY'
import json, pathlib
p = pathlib.Path('/root/autodl-tmp/eval/v41/v41_tool_v27style_bfcl400.jsonl')
if p.exists():
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get('ok'))
    print('V41_TOOL_V27STYLE_BFCL400', {'n': len(rows), 'ok': ok, 'rate': round(100*ok/max(1,len(rows)), 2)}, flush=True)
PY
else
  echo "[$(date '+%H:%M:%S')] v41_tool_v27style missing checkpoint"
fi

# ---- 3) translation + English: V31 English mix + 3x V33 real mix; 18.6M / 4500 steps
CKPT_MT=/root/autodl-tmp/experts_v23/reasoning_v41_mt_en_v27style.pt
echo "[$(date '+%H:%M:%S')] v41_mt_en_v27style train start (raw base, 4500 steps)"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$M/v41_mt_en_mix.jsonl" \
  --out "$CKPT_MT" --steps 4500 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 150 \
  --log-every 100 --save-every 4500 --no-replacement --seed 1337 \
  > /root/_dl/train_v41_mt_en_v27style.log 2>&1
echo "[$(date '+%H:%M:%S')] v41_mt_en_v27style train rc=$?"
if [ -f "$CKPT_MT" ]; then
  eval_board v41_mt_en_v27style "$CKPT_MT"
  "$PY" -u ops/eval/_eval_wmt23_translation.py --ckpt "$CKPT_MT" \
    --data-dir "$G/mt_v33/src/wmt23" --out "$WMT/v41_mt_en_v27style.jsonl" --n 100 --max-new 160
  echo "[$(date '+%H:%M:%S')] v41_mt_en_v27style WMT run rc=$?"
  HYPARGS=("$WMT/v41_mt_en_v27style.jsonl")
  [ -f "$WMT/v33_mt_dpo2.jsonl" ] && HYPARGS+=("$WMT/v33_mt_dpo2.jsonl")
  [ -f "$WMT/v39_mt_en.jsonl" ] && HYPARGS+=("$WMT/v39_mt_en.jsonl")
  HF_ENDPOINT=https://hf-mirror.com /root/autodl-tmp/comet_venv/bin/python -u ops/eval/_score_wmt23.py \
    --hyps "${HYPARGS[@]}" --model-dir /root/autodl-tmp/models/comet \
    --out "$EV/wmt23_v41_mt_en_v27style_scores.json"
  echo "[$(date '+%H:%M:%S')] v41_mt_en_v27style WMT COMET rc=$?"
else
  echo "[$(date '+%H:%M:%S')] v41_mt_en_v27style missing checkpoint"
fi

echo "V41_V27STYLE_EXPERTS_DONE $(date '+%F %T')"
