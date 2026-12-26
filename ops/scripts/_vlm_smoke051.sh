#!/bin/bash
# 051 视觉冒烟：冻结 SigLIP + 冻结 1.5B（83.3%），只训投影层
set -u
LOG=${HOME}/_vlm_smoke.log
exec >> "$LOG" 2>&1
cd ${HOME}/repo || exit 1
echo "===== 视觉冒烟 $(date '+%F %T') ====="
${HOME}/miniconda3/bin/python -u ops/vlm/train_align.py \
  --ckpt ${CKPT_DIR}/ckpt1p5/base83.3p.pt \
  --tsv '${CKPT_DIR}/vlm_data/raw/ccocr/multi_scene_ocr/*/*.tsv' \
  --tok ${CKPT_DIR}/tokenizer65k/tokenizer.json \
  --n-samples 300 --steps 300 --batch 4 --lr 1e-3 --max-text 192 \
  --out ${CKPT_DIR}/vlm_data/projector_smoke_1123.pt
echo "[$(date '+%F %T')] rc=$?"
ls -lh ${CKPT_DIR}/vlm_data/projector_smoke_1123.pt 2>/dev/null
touch ${HOME}/_vlm_smoke.done
echo "===== 结束 $(date '+%F %T') ====="
