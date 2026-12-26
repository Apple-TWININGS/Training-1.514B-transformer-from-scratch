#!/bin/bash
# 051：100% 主干视觉续训（2026-11-26）——文本 val 前后对照 + 从 93% 投影层继续
set -u
PY=${HOME}/miniconda3/bin/python
CK=${CKPT_DIR}/ckpt_100p/base100p.pt
OUT=${CKPT_DIR}/vlm_data/projector_align100_1126.pt
LOG=${HOME}/_vlm_align100.log
exec >> "$LOG" 2>&1
echo "== [$(date '+%F %T')] 等待 base100p.pt"
while [ ! -f "$CK" ] || [ "$(stat -c %s "$CK" 2>/dev/null || echo 0)" -lt 16000000000 ]; do sleep 30; done
echo "== [$(date '+%F %T')] base100p 就绪"

cd ${HOME}/repo
$PY -u ops/vlm/_text_val_check.py --ckpt "$CK" --tag before

$PY -u ops/vlm/train_align.py --ckpt "$CK" \
    --tsv '${CKPT_DIR}/vlm_data/raw/ccocr/**/*.tsv' \
    --n-samples 40000 --steps 6000 --batch 4 --lr 5e-4 \
    --init-proj ${CKPT_DIR}/vlm_data/projector_align93_1126.pt \
    --out "$OUT"

$PY -u ops/vlm/_text_val_check.py --ckpt "$CK" --tag after --json "$OUT"
echo "== [$(date '+%F %T')] 视觉 100% 续训完成"
touch ${HOME}/_vlm_align100.done
