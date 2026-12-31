#!/bin/bash
# V40: re-run the three V39 full-parameter experts from RAW BASE, not SFT-init.
# Same 72:28 mixes as V39 (so the initialization is the only intended change).
# 610-v3 and 610-v3-no-Indonesian (604; user wants English translation only).
set -u
LOG=/root/_dl/v40_base_experts.log
exec >> "$LOG" 2>&1
echo "=== V40 raw-base experts start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
BASE=/root/autodl-tmp/ckpt_a3/latest.pt
G=/root/autodl-tmp/quality_new_experts
M=$G/v39
BOARD=/root/autodl-tmp/eval/board
EV=/root/autodl-tmp/eval/v40
WMT=/root/autodl-tmp/eval/wmt23
mkdir -p "$EV" "$BOARD" "$WMT"
export EVAL_DTYPE=bf16

[ -f "$BASE" ] || { echo "missing raw base $BASE"; exit 1; }
[ -f "$M/v39_mt_en_mix.jsonl" ] || { echo "missing V39 mt_en mix"; exit 1; }
[ -f "$M/v39_math_mix.jsonl" ] || { echo "missing V39 math mix"; exit 1; }
[ -f "$M/v39_tool_code_mix.jsonl" ] || { echo "missing V39 tool mix"; exit 1; }

eval_board () {
  name="$1"; ckpt="$2"
  "$PY" -u ops/eval/_board610_run.py --ckpt "$ckpt" \
    --out "$BOARD/${name}_610v3.jsonl" --bench-version v3
  echo "[$(date '+%H:%M:%S')] $name 610v3 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py \
    --answers "$BOARD/${name}_610v3.jsonl" --name "${name}_v3" --repo . --bench-version v3 \
    > "$BOARD/${name}_610v3_score.json"
  echo "[$(date '+%H:%M:%S')] $name 610v3 score rc=$?"
  "$PY" -u ops/eval/_board610_noind.py --answers "$BOARD/${name}_610v3.jsonl" \
    --repo . --bench-version v3 --json > "$BOARD/${name}_610v3_noind.json"
  echo "[$(date '+%H:%M:%S')] $name 610v3 noind score rc=$?"
}

# ---- 1) translation + English from raw base (V33 recipe: lr 1e-6, 1600 steps)
CKPT_MT=/root/autodl-tmp/experts_v23/reasoning_v40_mt_en_base.pt
echo "[$(date '+%H:%M:%S')] v40_mt_en_base train start (init raw base)"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$M/v39_mt_en_mix.jsonl" \
  --out "$CKPT_MT" --steps 1600 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 100 \
  --log-every 100 --save-every 1600 --no-replacement --seed 1337 \
  > /root/_dl/train_v40_mt_en_base.log 2>&1
echo "[$(date '+%H:%M:%S')] v40_mt_en_base train rc=$?"
if [ -f "$CKPT_MT" ]; then
  eval_board v40_mt_en_base "$CKPT_MT"
  "$PY" -u ops/eval/_eval_wmt23_translation.py --ckpt "$CKPT_MT" \
    --data-dir "$G/mt_v33/src/wmt23" --out "$WMT/v40_mt_en_base.jsonl" --n 100 --max-new 160
  echo "[$(date '+%H:%M:%S')] v40_mt_en_base WMT run rc=$?"
  HYPARGS=("$WMT/v40_mt_en_base.jsonl")
  [ -f "$WMT/v33_mt_dpo2.jsonl" ] && HYPARGS+=("$WMT/v33_mt_dpo2.jsonl")
  [ -f "$WMT/v39_mt_en.jsonl" ] && HYPARGS+=("$WMT/v39_mt_en.jsonl")
  HF_ENDPOINT=https://hf-mirror.com /root/autodl-tmp/comet_venv/bin/python -u ops/eval/_score_wmt23.py \
    --hyps "${HYPARGS[@]}" --model-dir /root/autodl-tmp/models/comet \
    --out "$EV/wmt23_v40_mt_en_base_scores.json"
  echo "[$(date '+%H:%M:%S')] v40_mt_en_base WMT COMET rc=$?"
else
  echo "[$(date '+%H:%M:%S')] v40_mt_en_base missing checkpoint"
fi

# ---- 2) math + short CoT from raw base
CKPT_MATH=/root/autodl-tmp/experts_v23/reasoning_v40_math_cot_base.pt
echo "[$(date '+%H:%M:%S')] v40_math_cot_base train start (init raw base)"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$M/v39_math_mix.jsonl" \
  --out "$CKPT_MATH" --steps 1500 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 100 \
  --log-every 100 --save-every 1500 --no-replacement --seed 1337 \
  > /root/_dl/train_v40_math_cot_base.log 2>&1
echo "[$(date '+%H:%M:%S')] v40_math_cot_base train rc=$?"
if [ -f "$CKPT_MATH" ]; then
  eval_board v40_math_cot_base "$CKPT_MATH"
  "$PY" -u ops/eval/_external_gsm_run.py --ckpt "$CKPT_MATH" --name v40_math_cot_base \
    --out-dir "$EV" --data docs/bench/external_small/gsm8k_100.jsonl --resume
  echo "[$(date '+%H:%M:%S')] v40_math_cot_base gsm100 rc=$?"
  "$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT_MATH" --tok "$TOK" \
    --data /root/autodl-tmp/eval/arith_holdout_200.jsonl \
    --out "$EV/v40_math_cot_base_arith_holdout.json" --name v40_math_cot_base --ban 0
  echo "[$(date '+%H:%M:%S')] v40_math_cot_base arith rc=$?"
  "$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT_MATH" --tok "$TOK" \
    --data /root/autodl-tmp/eval/math_extra_holdout_v31.jsonl \
    --out "$EV/v40_math_cot_base_math_extra_holdout.json" --name v40_math_cot_base --ban 0
  echo "[$(date '+%H:%M:%S')] v40_math_cot_base math_extra rc=$?"
else
  echo "[$(date '+%H:%M:%S')] v40_math_cot_base missing checkpoint"
fi

# ---- 3) tool + code from raw base
CKPT_TOOL=/root/autodl-tmp/experts_v23/reasoning_v40_tool_code_base.pt
echo "[$(date '+%H:%M:%S')] v40_tool_code_base train start (init raw base)"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$M/v39_tool_code_mix.jsonl" \
  --out "$CKPT_TOOL" --steps 1700 --pack 1 --batch 1 --seq 4096 --lr 1e-6 --warmup 100 \
  --log-every 100 --save-every 1700 --no-replacement --seed 1337 \
  > /root/_dl/train_v40_tool_code_base.log 2>&1
echo "[$(date '+%H:%M:%S')] v40_tool_code_base train rc=$?"
if [ -f "$CKPT_TOOL" ]; then
  eval_board v40_tool_code_base "$CKPT_TOOL"
  "$PY" -u ops/eval/_mbpp_bfcl_ext.py --task bfcl --out "$EV/v40_tool_code_base_bfcl400.jsonl" \
    --ckpt "$CKPT_TOOL" --data-dir /root/autodl-tmp/external_mbpp_bfcl/data \
    --dtype bf16 --max-new 160 --variant plain
  echo "[$(date '+%H:%M:%S')] v40_tool_code_base bfcl400 rc=$?"
  "$PY" - <<'PY'
import json, pathlib
p = pathlib.Path('/root/autodl-tmp/eval/v40/v40_tool_code_base_bfcl400.jsonl')
if p.exists():
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get('ok'))
    print('V40_TOOL_CODE_BASE_BFCL400', {'n': len(rows), 'ok': ok, 'rate': round(100*ok/max(1,len(rows)), 2)}, flush=True)
PY
else
  echo "[$(date '+%H:%M:%S')] v40_tool_code_base missing checkpoint"
fi

echo "V40_BASE_EXPERTS_DONE $(date '+%F %T')"
