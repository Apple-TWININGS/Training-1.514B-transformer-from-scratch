#!/usr/bin/env bash
# 002 上：把干净子集合并成交付文件，再做一次全量执行验证。
# 用法：bash ops/sft/_assemble_002.sh [target]
set -u
cd ${HOME}/code_sft_v3
TARGET=${1:-10200}
echo "ASSEMBLE target=$TARGET $(date -Is)"
python3 ops/sft/_merge_code_sft_v2.py --cache work/clean --target "$TARGET" \
    --out data/sft/code_sft_v2.jsonl 2>&1 | tail -14
echo "=== 全量复验（交付文件） ==="
python3 ops/sft/_verify_code_sft.py --data data/sft/code_sft_v2.jsonl --jobs 32 \
    --report work/reports/final_verify.json 2>&1 | tail -14
