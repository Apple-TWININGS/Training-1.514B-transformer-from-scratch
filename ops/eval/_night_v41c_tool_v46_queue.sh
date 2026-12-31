#!/bin/bash
# Night queue 2026-12-31 (written while the user is offline):
#   A. V41c  real-only translation SFT from V33-DPO2 (600 steps, lr 1e-7)
#            -> 610-v3en + WMT23 COMET + empty count
#   B. Tool  V41 tool + V32 agent_code soup (0.6/0.4)
#            -> 610-v3en + BFCL-400
#   C. V46   Soup-anchored MoE router (SFT-Soup anchor + 5 newer experts)
#            -> 610-v3en
# All stages are sequential on the single GPU.  A stage is skipped if the
# remote clock is already past the cutoff (03:20 CST = 02:20 local) so the
# machine is not still training at shutdown time.
set -u
LOG=/root/_dl/night_v41c_tool_v46.log
exec >> "$LOG" 2>&1
echo "=== night V41c/tool/V46 queue start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
G=/root/autodl-tmp/quality_new_experts
N="$G/night_20261231"
BOARD=/root/autodl-tmp/eval/board
WMT=/root/autodl-tmp/eval/wmt23
EV41C=/root/autodl-tmp/eval/v41c
EVTOOL=/root/autodl-tmp/eval/v41d_tool
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
mkdir -p "$N" "$BOARD" "$WMT" "$EV41C" "$EVTOOL"
export EVAL_DTYPE=bf16

past_cutoff() { [ "$(date +%H%M)" -ge 0320 ]; }

# 1) wait for V42b recovery queue (RECOVER_V41B_V42B_DONE)
t0=$(date +%s)
while ! grep -q 'RECOVER_V41B_V42B_DONE' /root/_dl/recover_v41b_v42b.log 2>/dev/null; do
  if [ $(( $(date +%s) - t0 )) -gt 7200 ]; then echo "recovery wait timeout"; break; fi
  sleep 20
done
echo "[$(date '+%T')] recovery queue done (or timeout)"

# ---------------- A. V41c real-only translation ----------------
if ! past_cutoff; then
  # wait for the CPU mix builder started at 00:13
  t0=$(date +%s)
  while [ ! -s "$G/v41/v41c_mt_real_mix.jsonl" ]; do
    if [ $(( $(date +%s) - t0 )) -gt 1800 ]; then echo "v41c mix wait timeout"; break; fi
    sleep 20
  done
  if [ ! -s "$G/v41/v41c_mt_real_domain.jsonl" ]; then
    "$PY" -u ops/sft/_build_v41c_mt_real.py --out "$G/v41/v41c_mt_real_domain.jsonl" > /root/_dl/build_v41c_domain.log 2>&1
    echo "v41c domain build rc=$?"
  fi
  if [ ! -s "$G/v41/v41c_mt_real_mix.jsonl" ]; then
    "$PY" -u ops/sft/_build_v33_mix.py --domain-jsonl "$G/v41/v41c_mt_real_domain.jsonl" \
      --out "$G/v41/v41c_mt_real_mix.jsonl" --steps 600 --domain-share 0.72 > /root/_dl/build_v41c_mix.log 2>&1
    echo "v41c mix build rc=$?"
  fi
  INIT=/root/autodl-tmp/experts_v23/reasoning_v33_mt_dpo2.pt
  CKPT=/root/autodl-tmp/experts_v23/reasoning_v41c_mt_real.pt
  echo "[$(date '+%T')] V41c train start init=$INIT mix=$G/v41/v41c_mt_real_mix.jsonl"
  "$PY" -u ops/train/_sft_from_ckpt_051.py --init "$INIT" --sft "$G/v41/v41c_mt_real_mix.jsonl" \
    --out "$CKPT" --steps 600 --pack 1 --batch 1 --seq 4096 --lr 1e-7 --warmup 60 \
    --log-every 100 --save-every 600 --no-replacement --seed 1337 \
    > /root/_dl/train_v41c_mt_real.log 2>&1
  echo "[$(date '+%T')] V41c train rc=$?"
  if [ -f "$CKPT" ]; then
    "$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" --out "$BOARD/v41c_mt_real_610v3en.jsonl" --bench-version v3en
    "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v41c_mt_real_610v3en.jsonl" --name v41c_mt_real_v3en --repo . --bench-version v3en > "$BOARD/v41c_mt_real_610v3en_score.json"
    echo "[$(date '+%T')] V41c 610v3en done"
    "$PY" -u ops/eval/_eval_wmt23_translation.py --ckpt "$CKPT" --data-dir "$G/mt_v33/src/wmt23" --out "$WMT/v41c_mt_real.jsonl" --n 100 --max-new 160
    echo "[$(date '+%T')] V41c WMT run rc=$?"
    "$PY" - <<'EOF'
import json
rows=[json.loads(l) for l in open("/root/autodl-tmp/eval/wmt23/v41c_mt_real.jsonl",encoding="utf-8") if l.strip()]
empty=[r for r in rows if not str(r.get("hyp","")).strip()]
print(f"V41c_WMT_EMPTY {len(empty)}/{len(rows)}",flush=True)
EOF
    HYPARGS=("$WMT/v41c_mt_real.jsonl")
    [ -f "$WMT/v41b_mt_pure.jsonl" ] && HYPARGS+=("$WMT/v41b_mt_pure.jsonl")
    [ -f "$WMT/v33_mt_dpo2.jsonl" ] && HYPARGS+=("$WMT/v33_mt_dpo2.jsonl")
    [ -f "$WMT/v39_mt_en.jsonl" ] && HYPARGS+=("$WMT/v39_mt_en.jsonl")
    [ -f "$WMT/v41_mt_en_clean.jsonl" ] && HYPARGS+=("$WMT/v41_mt_en_clean.jsonl")
    HF_ENDPOINT=https://hf-mirror.com /root/autodl-tmp/comet_venv/bin/python -u ops/eval/_score_wmt23.py \
      --hyps "${HYPARGS[@]}" --model-dir /root/autodl-tmp/models/comet --out "$EV41C/wmt23_v41c_mt_real_scores.json"
    echo "[$(date '+%T')] V41c WMT COMET rc=$?"
  fi
fi
echo "V41C_DONE $(date '+%F %T')"

# ---------------- B. tool arm: V41 tool + V32 agent_code soup ----------------
if ! past_cutoff; then
  V41TOOL=/root/autodl-tmp/experts_v23/reasoning_v41_tool_v27style.pt
  V32=/root/autodl-tmp/experts_v23/reasoning_v32_agent_code.pt
  SOUP="$N/tool_soup_v41v32_6040.pt"
  if [ ! -f "$SOUP" ]; then
    echo "[$(date '+%T')] tool soup merge 0.6 V41tool + 0.4 V32agent_code"
    "$PY" -u ops/eval/_soup_merge.py --ckpts "$V41TOOL" "$V32" --weights 0.6,0.4 --out "$SOUP" \
      > /root/_dl/merge_tool_soup_6040.log 2>&1
    echo "[$(date '+%T')] tool soup merge rc=$?"
  fi
  if [ -f "$SOUP" ]; then
    "$PY" -u ops/eval/_mbpp_bfcl_ext.py --task bfcl --out "$EVTOOL/tool_soup_v41v32_6040_bfcl400.jsonl" \
      --ckpt "$SOUP" --data-dir /root/autodl-tmp/external_mbpp_bfcl/data \
      --dtype bf16 --max-new 160 --variant plain
    echo "[$(date '+%T')] tool soup bfcl400 rc=$?"
    "$PY" - <<'EOF'
import json, pathlib
p = pathlib.Path('/root/autodl-tmp/eval/v41d_tool/tool_soup_v41v32_6040_bfcl400.jsonl')
if p.exists():
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get('ok'))
    print('TOOL_SOUP_6040_BFCL400', {'n': len(rows), 'ok': ok, 'rate': round(100*ok/max(1,len(rows)), 2)}, flush=True)
EOF
    "$PY" -u ops/eval/_board610_run.py --ckpt "$SOUP" --out "$BOARD/tool_soup_v41v32_6040_610v3en.jsonl" --bench-version v3en
    "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/tool_soup_v41v32_6040_610v3en.jsonl" --name tool_soup_v41v32_6040_v3en --repo . --bench-version v3en > "$BOARD/tool_soup_v41v32_6040_610v3en_score.json"
    echo "[$(date '+%T')] tool soup 610v3en done"
  fi
fi
echo "TOOL_SOUP_DONE $(date '+%F %T')"

# ---------------- C. V46 soup-anchored MoE router ----------------
if ! past_cutoff; then
  M=/root/autodl-tmp/moe_v46_soup_anchor
  SOUP=/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt
  if [ ! -f "$M/init/model.safetensors" ]; then
    echo "[$(date '+%T')] V46 build init"
    "$PY" -u ops/train/_build_moe_v23.py \
      --shared "$SOUP" \
      --expert soup="$SOUP" \
      --expert v41_math=/root/autodl-tmp/experts_v23/reasoning_v41_math_v27style.pt \
      --expert v41_tool=/root/autodl-tmp/experts_v23/reasoning_v41_tool_v27style.pt \
      --expert v42_gsm=/root/autodl-tmp/experts_v23/reasoning_v42_gsm_v27style.pt \
      --expert ultradata_if=/root/autodl-tmp/quality_new_experts/ultradata_if_arm.pt \
      --expert v29_agent_code=/root/autodl-tmp/experts_v23/reasoning_v29_agent_code.pt \
      --tok "$TOK" --out "$M/init" --top-k 2 --aux-coef 0.02 --seed 20261228 \
      > /root/_dl/v46_build.log 2>&1
    echo "[$(date '+%T')] V46 build rc=$?"
  fi
  echo "[$(date '+%T')] V46 router train start (6000 steps)"
  "$PY" -u ops/train/_v31_anchor_router_train.py \
    --v30-dir "$M/init" --out "$M/v46_router.pt" \
    --data /root/autodl-tmp/sft_v20_extra/router_mix_v23.jsonl --tok "$TOK" \
    --steps 6000 --batch 4 --seq 2048 --lr 1e-3 --warmup 100 \
    --log-every 100 --save-every 1000 --seed 20261228 \
    --init-bias -2.0 --anchor-index 0 \
    > /root/_dl/train_v46_soup_anchor.log 2>&1
  echo "[$(date '+%T')] V46 router train rc=$?"
  if [ -f "$M/v46_router.pt" ]; then
    V31_ROUTER="$M/v46_router.pt" V31_ANCHOR_INDEX=0 \
      "$PY" -u ops/eval/_v31_anchor_board_run.py --ckpt "$M/init" \
      --out "$BOARD/v46_soup_anchor_610v3en.jsonl" --bench-version v3en
    echo "[$(date '+%T')] V46 610v3en run rc=$?"
    "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v46_soup_anchor_610v3en.jsonl" \
      --name v46_soup_anchor_v3en --repo . --bench-version v3en \
      > "$BOARD/v46_soup_anchor_610v3en_score.json"
    echo "[$(date '+%T')] V46 610v3en score rc=$?"
  fi
fi
echo "V46_SOUPANCHOR_DONE $(date '+%F %T')"
echo "NIGHT_QUEUE_DONE $(date '+%F %T')"
