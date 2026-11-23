#!/bin/bash
# 002 → 051：把 vlm_data 推过去（只走网络，不碰 002 的卡）
set -u
LOG=/root/_vlm_to051.log
exec >> "$LOG" 2>&1
echo "===== 开始 $(date '+%F %T') ====="
sshpass -p 'IK//UCWl9A3/' rsync -a --info=progress2 --inplace --partial \
  -e 'ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p 15553' \
  /root/autodl-tmp/vlm_data/ root@connect.nma1.seetacloud.com:/root/autodl-tmp/vlm_data/ \
  && echo "  ✓ 传完" || echo "  ✗ 失败"
du -sh /root/autodl-tmp/vlm_data
touch /root/_vlm_to051.done
echo "===== 结束 $(date '+%F %T') ====="
