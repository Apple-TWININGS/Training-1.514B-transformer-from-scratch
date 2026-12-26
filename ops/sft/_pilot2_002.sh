#!/usr/bin/env bash
# 200 条成本试点：5 类 × 40 条，workers=12，单批 8 题，max_tokens 1600，关思考。
# 产物隔离到 .cache/code_sft_v2/pilot2，避免污染主池。
set -u
cd ${HOME}/code_sft_v3
export DEEPSEEK_API_KEY=$(tr -d '\r\n' < .key)
export CODE_SFT_CONC=12
export GEN_BATCH=8
export CODE_SFT_MAXTOK=1600
export GEN_THINKING=0
export CODE_SFT_OUTDIR=${HOME}/code_sft_v3/.cache/code_sft_v2/pilot2
mkdir -p "$CODE_SFT_OUTDIR" work/logs
echo "PILOT2 start $(date -Is)"
for spec in py_func:40 py_bugfix:40 py_data:40 sql:40 shell:40; do
  k=${spec%%:*}; t=${spec##*:}
  echo "=== gen $k target=$t ==="
  /usr/bin/env python3 ops/sft/_gen_code_sft_v2.py \
      --kind "$k" --target "$t" --workers 12 --batch0 700000 \
      2>&1 | tee "work/logs/pilot2_${k}.log" | tail -4
done
echo "PILOT2 gen done $(date -Is)"
echo "=== verify all pilot rows ==="
cat "$CODE_SFT_OUTDIR"/raw_*.jsonl > "$CODE_SFT_OUTDIR"/pilot_all.jsonl 2>/dev/null || true
wc -l "$CODE_SFT_OUTDIR"/pilot_all.jsonl
python3 ops/sft/_verify_code_sft.py --data "$CODE_SFT_OUTDIR"/pilot_all.jsonl --jobs 16 \
    --report work/reports/pilot2.json 2>&1 | tail -20
