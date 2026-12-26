#!/bin/bash
set -u
echo '=== 051 搬运进程 ==='
pgrep -af '_move_051|rsync' | grep -v pgrep || echo '(已结束)'
echo '=== 日志尾 ==='
tail -25 ${HOME}/_move510.log
echo '=== 010 容量 ==='
SSHPASS="${SSHPASS:?set SSHPASS env var}" sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> 'df -BG ${CKPT_DIR} | tail -1; du -sh ${CKPT_DIR}/from-051/* 2>/dev/null | sort -hr | head -12' 2>&1 | tail -16
