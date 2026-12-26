#!/bin/bash
# 对齐跑完 → 立刻做验证（喂图 / 不喂图 对照，读字效果）
set -u
LOG=${HOME}/_vlm_verify.log
exec >> "$LOG" 2>&1
cd ${HOME}/repo || exit 1
echo "===== 等对齐结束 $(date '+%F %T') ====="
for i in $(seq 1 300); do
  [ -f ${HOME}/_vlm_align2.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] done= $(ls ${HOME}/_vlm_align2.done 2>/dev/null || echo 超时)"
echo "--- 末尾 loss ---"
grep '^step' ${HOME}/_vlm_align2.log | tail -5

echo "===== 验证：读图中文字 $(date '+%F %T') ====="
${HOME}/miniconda3/bin/python -u ops/vlm/eval_smoke.py \
  --ckpt ${CKPT_DIR}/ckpt1p5/base83.3p.pt \
  --proj ${CKPT_DIR}/vlm_data/projector_align2ep_1123.pt \
  --tsv '${CKPT_DIR}/vlm_data/raw/ccocr/multi_scene_ocr/*/*.tsv' \
  --n 5 --max-new 40 2>&1 | tail -40
echo "[$(date '+%F %T')] 验证结束"
touch ${HOME}/_vlm_verify.done
