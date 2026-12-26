#!/bin/bash
# 021 → 051：把 base83.3p.pt 推过去给视觉用（只走网络）
set -u
LOG=${HOME}/_base_to051.log
exec >> "$LOG" 2>&1
echo "===== 开始 $(date '+%F %T') ====="
sshpass -p '<REDACTED>' rsync -a --inplace --partial --info=progress2 \
  -e 'ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p 15553' \
  ${CKPT_DIR}/ckpt1p5/base83.3p.pt \
  root@<TRAIN_HOST>:${CKPT_DIR}/ckpt1p5/base83.3p.pt \
  && echo "  ✓ 传完" || echo "  ✗ 失败"
touch ${HOME}/_base_to051.done
echo "===== 结束 $(date '+%F %T') ====="
