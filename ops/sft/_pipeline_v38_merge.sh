#!/bin/bash
# V38 soup search after the balanced general140_v25 / 610-v3 switch.
# Seeds (610-v3): soup_all 351, soup_core 339, ties5 337, v32 336, base 334,
# v33_dpo 320, v28 322.  New candidates add V28, use V33-DPO, raise V32 weight,
# weight knowledge/format higher, and one TIES6 with V28.
set -u
LOG=/root/_dl/v38_merge.log
exec >> "$LOG" 2>&1
echo "=== v38 soup screen start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
EXP=/root/autodl-tmp/experts_v23
OUT=/root/autodl-tmp/quality_new_experts/v38_merge
EV=/root/autodl-tmp/eval
BASE=/root/autodl-tmp/ckpt_sft_v102_full.pt
K=$EXP/reasoning_v31_knowledge.pt
F=$EXP/reasoning_v31_fmt.pt
A=$EXP/reasoning_v32_agent_code.pt
T=$EXP/reasoning_v33_mt_dpo2.pt
D=$EXP/reasoning_v33_mt_dpo.pt
E=$EXP/reasoning_v34_english_patch.pt
N=$EXP/reasoning_v28_english.pt
mkdir -p "$OUT"

run_eval () {
  name=$1; ckpt=$2
  "$PY" -u ops/eval/_board610_run.py --ckpt "$ckpt" --out $EV/board/${name}_610v3.jsonl --bench-version v3
  echo "[$(date '+%H:%M:%S')] $name 610v3 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers $EV/board/${name}_610v3.jsonl --name "${name}_v3" --repo . --bench-version v3 > $EV/board/${name}_610v3_score.json
  echo "[$(date '+%H:%M:%S')] $name 610v3 score rc=$?"
}

if [ -f "$OUT/v38_soup_v28.pt" ]; then echo "[$(date '+%H:%M:%S')] v38_soup_v28 ckpt exists, skip merge"; else
echo "[$(date '+%H:%M:%S')] v38_soup_v28 merge start"
"$PY" -u ops/eval/_soup_merge.py --ckpts "$BASE" "$K" "$F" "$A" "$T" "$E" "$N" \
  --weights 0.40,0.10,0.10,0.10,0.10,0.10,0.10 --out "$OUT/v38_soup_v28.pt" > /root/_dl/v38_soup_v28_merge.log 2>&1
echo "[$(date '+%H:%M:%S')] v38_soup_v28 merge rc=$?"
fi
[ -f "$OUT/v38_soup_v28.pt" ] && run_eval v38_soup_v28 "$OUT/v38_soup_v28.pt"

if [ -f "$OUT/v38_soup_v28_dpo.pt" ]; then echo "[$(date '+%H:%M:%S')] v38_soup_v28_dpo ckpt exists, skip merge"; else
echo "[$(date '+%H:%M:%S')] v38_soup_v28_dpo merge start"
"$PY" -u ops/eval/_soup_merge.py --ckpts "$BASE" "$K" "$F" "$A" "$D" "$E" "$N" \
  --weights 0.40,0.10,0.10,0.10,0.10,0.10,0.10 --out "$OUT/v38_soup_v28_dpo.pt" > /root/_dl/v38_soup_v28_dpo_merge.log 2>&1
echo "[$(date '+%H:%M:%S')] v38_soup_v28_dpo merge rc=$?"
fi
[ -f "$OUT/v38_soup_v28_dpo.pt" ] && run_eval v38_soup_v28_dpo "$OUT/v38_soup_v28_dpo.pt"

if [ -f "$OUT/v38_soup_v32_20_v28.pt" ]; then echo "[$(date '+%H:%M:%S')] v38_soup_v32_20_v28 ckpt exists, skip merge"; else
echo "[$(date '+%H:%M:%S')] v38_soup_v32_20_v28 merge start"
"$PY" -u ops/eval/_soup_merge.py --ckpts "$BASE" "$K" "$F" "$A" "$T" "$E" "$N" \
  --weights 0.36,0.10,0.10,0.20,0.07,0.07,0.10 --out "$OUT/v38_soup_v32_20_v28.pt" > /root/_dl/v38_soup_v32_20_v28_merge.log 2>&1
echo "[$(date '+%H:%M:%S')] v38_soup_v32_20_v28 merge rc=$?"
fi
[ -f "$OUT/v38_soup_v32_20_v28.pt" ] && run_eval v38_soup_v32_20_v28 "$OUT/v38_soup_v32_20_v28.pt"

if [ -f "$OUT/v38_soup_knowfmt.pt" ]; then echo "[$(date '+%H:%M:%S')] v38_soup_knowfmt ckpt exists, skip merge"; else
echo "[$(date '+%H:%M:%S')] v38_soup_knowfmt merge start"
"$PY" -u ops/eval/_soup_merge.py --ckpts "$BASE" "$K" "$F" "$A" "$T" "$E" \
  --weights 0.40,0.16,0.16,0.10,0.12,0.06 --out "$OUT/v38_soup_knowfmt.pt" > /root/_dl/v38_soup_knowfmt_merge.log 2>&1
echo "[$(date '+%H:%M:%S')] v38_soup_knowfmt merge rc=$?"
fi
[ -f "$OUT/v38_soup_knowfmt.pt" ] && run_eval v38_soup_knowfmt "$OUT/v38_soup_knowfmt.pt"

if [ -f "$OUT/v38_ties6_v28.pt" ]; then echo "[$(date '+%H:%M:%S')] v38_ties6_v28 ckpt exists, skip merge"; else
echo "[$(date '+%H:%M:%S')] v38_ties6_v28 merge start"
"$PY" -u ops/eval/_ties_merge_v2.py --base "$BASE" --ckpts "$K" "$F" "$A" "$T" "$E" "$N" \
  --weights 0.1667,0.1667,0.1667,0.1667,0.1667,0.1665 --trim 0.2 --out "$OUT/v38_ties6_v28.pt" > /root/_dl/v38_ties6_v28_merge.log 2>&1
echo "[$(date '+%H:%M:%S')] v38_ties6_v28 merge rc=$?"
fi
[ -f "$OUT/v38_ties6_v28.pt" ] && run_eval v38_ties6_v28 "$OUT/v38_ties6_v28.pt"

echo "V38_MERGE_DONE $(date '+%F %T')"
