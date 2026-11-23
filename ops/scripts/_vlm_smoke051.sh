#!/bin/bash
# 051 视觉冒烟：冻结 SigLIP + 冻结 1.5B（83.3%），只训投影层
set -u
LOG=/root/_vlm_smoke.log
exec >> "$LOG" 2>&1
cd /root/repo || exit 1
echo "===== 视觉冒烟 $(date '+%F %T') ====="
/root/miniconda3/bin/python -u ops/vlm/train_align.py \
  --ckpt /root/autodl-tmp/ckpt1p5/base83.3p.pt \
  --tsv '/root/autodl-tmp/vlm_data/raw/ccocr/multi_scene_ocr/*/*.tsv' \
  --tok /root/autodl-tmp/tokenizer65k/tokenizer.json \
  --n-samples 300 --steps 300 --batch 4 --lr 1e-3 --max-text 192 \
  --out /root/autodl-tmp/vlm_data/projector_smoke_1123.pt
echo "[$(date '+%F %T')] rc=$?"
ls -lh /root/autodl-tmp/vlm_data/projector_smoke_1123.pt 2>/dev/null
touch /root/_vlm_smoke.done
echo "===== 结束 $(date '+%F %T') ====="
