#!/bin/bash
# 021 → 051：把 base83.3p.pt 推过去给视觉用（只走网络）
set -u
LOG=/root/_base_to051.log
exec >> "$LOG" 2>&1
echo "===== 开始 $(date '+%F %T') ====="
sshpass -p 'IK//UCWl9A3/' rsync -a --inplace --partial --info=progress2 \
  -e 'ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p 15553' \
  /root/autodl-tmp/ckpt1p5/base83.3p.pt \
  root@connect.nma1.seetacloud.com:/root/autodl-tmp/ckpt1p5/base83.3p.pt \
  && echo "  ✓ 传完" || echo "  ✗ 失败"
touch /root/_base_to051.done
echo "===== 结束 $(date '+%F %T') ====="
