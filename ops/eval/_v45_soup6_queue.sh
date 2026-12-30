#!/bin/bash
# V45 SoupMoE: first of two new MoE attempts (2026-12-30).
#
# Fresh 6-expert top-2 MoE built from the exact SFT-Soup ingredients:
#   shared attention/embed/norm: SFT-10.2 final (raw 233k base)
#   expert MLPs: SFT-10.2, V31 knowledge, V31 format, V32 agent+code,
#                V33-DPO2, V28 English
# Router-only training: same recipe as V30 (6000 steps, batch 4x2048, lr 1e-3,
# aux 0.02, seed 20261228, router_mix_v23.jsonl).  Evaluate on 610-v3en.
#
# V31b (the old MLP-only bias check) is deferred until after the new V45/V46
# attempts and V44 story; it waits for the V41 mt queue, so V45 starts first.
set -u
LOG=/root/_dl/v45_soup6.log
exec >> "$LOG" 2>&1
echo "=== V45 SoupMoE queue start $(date '+%F %T') ==="
t0=$(date +%s)
while ! grep -q 'V41_MT_EN_CLEAN_DONE' /root/_dl/v41_mt_en_clean.log 2>/dev/null; do
  now=$(date +%s)
  if [ $((now - t0)) -gt 21600 ]; then echo "wait timeout after 6h"; break; fi
  sleep 60
done
echo "=== V41 mt queue done (or timeout); V45 start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt_sft_v102_full.pt
M=/root/autodl-tmp/moe_v45_soup6
BOARD=/root/autodl-tmp/eval/board
TOK=/root/autodl-tmp/tokenizer65k/tokenizer.json
mkdir -p "$M" "$BOARD"
export EVAL_DTYPE=bf16

if [ ! -f "$M/init/config.json" ]; then
  echo "[$(date '+%H:%M:%S')] build init"
  "$PY" -u ops/train/_build_moe_v23.py \
    --shared "$BASE" \
    --expert sft102="$BASE" \
    --expert v31_knowledge=/root/autodl-tmp/experts_v23/reasoning_v31_knowledge.pt \
    --expert v31_fmt=/root/autodl-tmp/experts_v23/reasoning_v31_fmt.pt \
    --expert v32_agent_code=/root/autodl-tmp/experts_v23/reasoning_v32_agent_code.pt \
    --expert v33_dpo2=/root/autodl-tmp/experts_v23/reasoning_v33_mt_dpo2.pt \
    --expert v28_english=/root/autodl-tmp/experts_v23/reasoning_v28_english.pt \
    --tok "$TOK" --out "$M/init" --top-k 2 --aux-coef 0.02 --seed 20261228 \
    > /root/_dl/v45_build.log 2>&1
  echo "[$(date '+%H:%M:%S')] build rc=$?"
fi

if [ ! -f "$M/router/config.json" ]; then
  "$PY" -u ops/train/_train_moe_router_v23.py \
    --init "$M/init" --data /root/autodl-tmp/sft_v20_extra/router_mix_v23.jsonl \
    --tok "$TOK" --out "$M/router" --router-dir "$M" \
    --steps 6000 --batch 4 --seq 2048 --lr 1e-3 --warmup 100 \
    --log-every 100 --save-every 1000 --seed 20261228 --aux-coef 0.02 \
    > /root/_dl/train_v45_soup6.log 2>&1
  echo "[$(date '+%H:%M:%S')] V45 router train rc=$?"
fi

if [ -f "$M/router/config.json" ]; then
  "$PY" -u ops/eval/_moe_board_run.py --ckpt "$M/router" \
    --out "$BOARD/v45_soup6_610v3en.jsonl" --bench-version v3en
  echo "[$(date '+%H:%M:%S')] V45 610v3en run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers "$BOARD/v45_soup6_610v3en.jsonl" \
    --name v45_soup6_v3en --repo . --bench-version v3en \
    > "$BOARD/v45_soup6_610v3en_score.json"
  echo "[$(date '+%H:%M:%S')] V45 610v3en score rc=$?"
else
  echo "[$(date '+%H:%M:%S')] V45 missing router"
fi
echo "V45_SOUP6_DONE $(date '+%F %T')"
