#!/bin/bash
# V39: three full-parameter experts (translation+English, math+CoT, tool+code).
# Waits for the UltraData IF ablation queue to finish, then runs sequentially on
# the single A800.  Each arm starts from the strongest existing full-parameter
# checkpoint for its domain and gets a new 72:28 domain:replay SFT mix.
set -u
LOG=/root/_dl/v39_experts_queue.log
exec >> "$LOG" 2>&1
echo "=== V39 full-parameter experts queue start $(date '+%F %T') ==="

while pgrep -f '[o]ps/eval/_ultradata_if_ablation_queue.sh' >/dev/null; do
  sleep 60
done
echo "=== IF ablation queue finished (or gone); V39 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
G=/root/autodl-tmp/quality_new_experts
V39=$G/v39
EV=/root/autodl-tmp/eval/v39
BOARD=/root/autodl-tmp/eval/board
mkdir -p "$V39" "$EV" "$BOARD"
export EVAL_DTYPE=bf16

# ---- domain selection + 72:28 replay mixes --------------------------------
for preset in mt_en math tool_code; do
  if [ ! -s "$V39/v39_${preset}_domain.jsonl" ]; then
    "$PY" -u ops/sft/_build_v39_domain.py --preset "$preset" --out-dir "$V39" --tok "$TOK"
    echo "[$(date '+%H:%M:%S')] domain $preset rc=$?"
  fi
done

if [ ! -s "$V39/v39_mt_en_mix.jsonl" ]; then
  "$PY" -u ops/sft/_build_v33_mix.py \
    --domain-jsonl "$V39/v39_mt_en_domain.jsonl" \
    --out "$V39/v39_mt_en_mix.jsonl" --summary "$V39/v39_mt_en_mix.summary.json" \
    --tok "$TOK" --steps 1200 --domain-share 0.72 --seed 20261230
  echo "[$(date '+%H:%M:%S')] mix mt_en rc=$?"
fi

if [ ! -s "$V39/v39_math_mix.jsonl" ]; then
  "$PY" -u ops/sft/_build_v33_mix.py \
    --domain-jsonl "$V39/v39_math_domain.jsonl" \
    --out "$V39/v39_math_mix.jsonl" --summary "$V39/v39_math_mix.summary.json" \
    --tok "$TOK" --steps 1500 --domain-share 0.72 --seed 20261230
  echo "[$(date '+%H:%M:%S')] mix math rc=$?"
fi

if [ ! -s "$V39/v39_tool_code_mix.jsonl" ]; then
  "$PY" -u ops/sft/_build_v33_mix.py \
    --domain-jsonl "$V39/v39_tool_code_domain.jsonl" \
    --out "$V39/v39_tool_code_mix.jsonl" --summary "$V39/v39_tool_code_mix.summary.json" \
    --tok "$TOK" --steps 1600 --domain-share 0.72 --seed 20261230
  echo "[$(date '+%H:%M:%S')] mix tool_code rc=$?"
fi

# ---- shared evaluations ---------------------------------------------------
eval_board610v3 () {
  name="$1"; ckpt="$2"
  "$PY" -u ops/eval/_board610_run.py --ckpt "$ckpt" \
    --out "$BOARD/${name}_610v3.jsonl" --bench-version v3
  echo "[$(date '+%H:%M:%S')] $name 610v3 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py \
    --answers "$BOARD/${name}_610v3.jsonl" --name "${name}_v3" --repo . --bench-version v3 \
    > "$BOARD/${name}_610v3_score.json"
  echo "[$(date '+%H:%M:%S')] $name 610v3 score rc=$?"
}

# ---- 1) translation + English --------------------------------------------
INIT_MT=/root/autodl-tmp/experts_v23/reasoning_v33_mt_dpo2.pt
CKPT_MT=/root/autodl-tmp/experts_v23/reasoning_v39_mt_en.pt
echo "[$(date '+%H:%M:%S')] v39_mt_en train start (init v33_mt_dpo2)"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$INIT_MT" --sft "$V39/v39_mt_en_mix.jsonl" \
  --out "$CKPT_MT" --steps 1200 --pack 1 --batch 1 --seq 4096 --lr 3e-7 --warmup 80 \
  --log-every 100 --save-every 1200 --no-replacement --seed 1337 \
  > /root/_dl/train_v39_mt_en.log 2>&1
echo "[$(date '+%H:%M:%S')] v39_mt_en train rc=$?"
if [ -f "$CKPT_MT" ]; then
  eval_board610v3 v39_mt_en "$CKPT_MT"
  "$PY" -u ops/eval/_eval_wmt23_translation.py --ckpt "$CKPT_MT" \
    --data-dir "$G/mt_v33/src/wmt23" --out /root/autodl-tmp/eval/wmt23/v39_mt_en.jsonl \
    --n 100 --max-new 160
  echo "[$(date '+%H:%M:%S')] v39_mt_en WMT run rc=$?"
  HYPARGS=(/root/autodl-tmp/eval/wmt23/v39_mt_en.jsonl)
  [ -f /root/autodl-tmp/eval/wmt23/v33_mt_dpo2.jsonl ] && HYPARGS+=(/root/autodl-tmp/eval/wmt23/v33_mt_dpo2.jsonl)
  HF_ENDPOINT=https://hf-mirror.com /root/autodl-tmp/comet_venv/bin/python -u ops/eval/_score_wmt23.py \
    --hyps "${HYPARGS[@]}" \
    --model-dir /root/autodl-tmp/models/comet --out /root/autodl-tmp/eval/v39/wmt23_v39_mt_en_scores.json
  echo "[$(date '+%H:%M:%S')] v39_mt_en WMT COMET rc=$?"
else
  echo "[$(date '+%H:%M:%S')] v39_mt_en missing checkpoint"
fi

# ---- 2) math + short CoT -------------------------------------------------
INIT_MATH=/root/autodl-tmp/ckpt_sft_v102_full.pt
CKPT_MATH=/root/autodl-tmp/experts_v23/reasoning_v39_math_cot.pt
echo "[$(date '+%H:%M:%S')] v39_math_cot train start (init SFT-10.2)"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$INIT_MATH" --sft "$V39/v39_math_mix.jsonl" \
  --out "$CKPT_MATH" --steps 1500 --pack 1 --batch 1 --seq 4096 --lr 5e-7 --warmup 100 \
  --log-every 100 --save-every 1500 --no-replacement --seed 1337 \
  > /root/_dl/train_v39_math_cot.log 2>&1
echo "[$(date '+%H:%M:%S')] v39_math_cot train rc=$?"
if [ -f "$CKPT_MATH" ]; then
  eval_board610v3 v39_math_cot "$CKPT_MATH"
  "$PY" -u ops/eval/_external_gsm_run.py --ckpt "$CKPT_MATH" --name v39_math_cot \
    --out-dir "$EV" --data docs/bench/external_small/gsm8k_100.jsonl --resume
  echo "[$(date '+%H:%M:%S')] v39_math_cot gsm100 rc=$?"
  "$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT_MATH" --tok "$TOK" \
    --data /root/autodl-tmp/eval/arith_holdout_200.jsonl \
    --out "$EV/v39_math_cot_arith_holdout.json" --name v39_math_cot --ban 0
  echo "[$(date '+%H:%M:%S')] v39_math_cot arith rc=$?"
  "$PY" -u ops/eval/_eval_arith_holdout.py --ckpt "$CKPT_MATH" --tok "$TOK" \
    --data /root/autodl-tmp/eval/math_extra_holdout_v31.jsonl \
    --out "$EV/v39_math_cot_math_extra_holdout.json" --name v39_math_cot --ban 0
  echo "[$(date '+%H:%M:%S')] v39_math_cot math_extra rc=$?"
else
  echo "[$(date '+%H:%M:%S')] v39_math_cot missing checkpoint"
fi

# ---- 3) tool + code ------------------------------------------------------
INIT_TOOL=/root/autodl-tmp/experts_v23/reasoning_v32_agent_code.pt
CKPT_TOOL=/root/autodl-tmp/experts_v23/reasoning_v39_tool_code.pt
echo "[$(date '+%H:%M:%S')] v39_tool_code train start (init V32 agent+code)"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init "$INIT_TOOL" --sft "$V39/v39_tool_code_mix.jsonl" \
  --out "$CKPT_TOOL" --steps 1600 --pack 1 --batch 1 --seq 4096 --lr 4e-7 --warmup 100 \
  --log-every 100 --save-every 1600 --no-replacement --seed 1337 \
  > /root/_dl/train_v39_tool_code.log 2>&1
echo "[$(date '+%H:%M:%S')] v39_tool_code train rc=$?"
if [ -f "$CKPT_TOOL" ]; then
  eval_board610v3 v39_tool_code "$CKPT_TOOL"
  "$PY" -u ops/eval/_mbpp_bfcl_ext.py --task bfcl --out "$EV/v39_tool_code_bfcl400.jsonl" \
    --ckpt "$CKPT_TOOL" --data-dir /root/autodl-tmp/external_mbpp_bfcl/data \
    --dtype bf16 --max-new 160 --variant plain
  echo "[$(date '+%H:%M:%S')] v39_tool_code bfcl400 rc=$?"
  "$PY" - <<'PY'
import json, pathlib
p = pathlib.Path('/root/autodl-tmp/eval/v39/v39_tool_code_bfcl400.jsonl')
if p.exists():
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get('ok'))
    print('V39_TOOL_CODE_BFCL400', {'n': len(rows), 'ok': ok, 'rate': round(100*ok/max(1,len(rows)), 2)}, flush=True)
PY
else
  echo "[$(date '+%H:%M:%S')] v39_tool_code missing checkpoint"
fi

echo "V39_FULLPARAM_EXPERTS_DONE $(date '+%F %T')"
