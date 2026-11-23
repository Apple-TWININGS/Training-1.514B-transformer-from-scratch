#!/bin/bash
# 对齐跑完 → 立刻做验证（喂图 / 不喂图 对照，读字效果）
set -u
LOG=/root/_vlm_verify.log
exec >> "$LOG" 2>&1
cd /root/repo || exit 1
echo "===== 等对齐结束 $(date '+%F %T') ====="
for i in $(seq 1 300); do
  [ -f /root/_vlm_align2.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] done= $(ls /root/_vlm_align2.done 2>/dev/null || echo 超时)"
echo "--- 末尾 loss ---"
grep '^step' /root/_vlm_align2.log | tail -5

echo "===== 验证：读图中文字 $(date '+%F %T') ====="
/root/miniconda3/bin/python -u ops/vlm/eval_smoke.py \
  --ckpt /root/autodl-tmp/ckpt1p5/base83.3p.pt \
  --proj /root/autodl-tmp/vlm_data/projector_align2ep_1123.pt \
  --tsv '/root/autodl-tmp/vlm_data/raw/ccocr/multi_scene_ocr/*/*.tsv' \
  --n 5 --max-new 40 2>&1 | tail -40
echo "[$(date '+%F %T')] 验证结束"
touch /root/_vlm_verify.done
