#!/bin/bash
# 阶段① 对齐：2 遍（不验证），冻结 SigLIP + 冻结 1.5B，只训投影层
set -u
LOG=/root/_vlm_align2.log
exec >> "$LOG" 2>&1
cd /root/repo || exit 1
echo "===== 对齐 2 遍 $(date '+%F %T') ====="
# 6 万对 × 2 遍 / batch 8 = 15,000 步
/root/miniconda3/bin/python -u ops/vlm/train_align.py \
  --ckpt /root/autodl-tmp/ckpt1p5/base83.3p.pt \
  --tsv '/root/autodl-tmp/vlm_data/raw/ccocr/multi_scene_ocr/*/*.tsv' \
  --tok /root/autodl-tmp/tokenizer65k/tokenizer.json \
  --n-samples 60000 --steps 15000 --batch 8 --lr 1e-3 --max-text 192 \
  --out /root/autodl-tmp/vlm_data/projector_align2ep_1123.pt
echo "[$(date '+%F %T')] rc=$?"
ls -lh /root/autodl-tmp/vlm_data/projector_align2ep_1123.pt 2>/dev/null
touch /root/_vlm_align2.done
echo "===== 结束 $(date '+%F %T') ====="
