#!/usr/bin/env bash
# 100 条试点：5 种语言 × 20 条，workers=16，产物隔离到 .cache/code_sft_v2/pilot
set -u
cd ${HOME}/code_sft_v3
export DEEPSEEK_API_KEY=$(tr -d '\r\n' < .key)
export CODE_SFT_CONC=16
export CODE_SFT_OUTDIR=${HOME}/code_sft_v3/.cache/code_sft_v2/pilot
mkdir -p "$CODE_SFT_OUTDIR"
echo "PILOT start $(date -Is)"
for k in py_func cpp java sql shell; do
  echo "=== gen $k ==="
  python3 ops/sft/_gen_code_sft_v2.py --kind "$k" --target 20 --workers 16 --batch0 900000 2>&1 | tail -6
done
echo "PILOT gen done $(date -Is)"
echo "=== verify pilot ==="
python3 ops/sft/_verify_code_sft.py --data "$CODE_SFT_OUTDIR"/raw_pilot_all.jsonl --jobs 16 2>&1 | tail -20 || true
