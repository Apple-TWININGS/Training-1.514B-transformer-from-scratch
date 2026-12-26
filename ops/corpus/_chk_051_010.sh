#!/bin/bash
set -u
echo '=== 进程 ==='
pgrep -af '_move_051_to_010|rsync' || echo '(无进程)'
echo '=== 日志 ==='
ls -l ${HOME}/_move510.log 2>/dev/null || echo '(没日志)'
tail -20 ${HOME}/_move510.log 2>/dev/null
echo '=== 010 已到 ==='
SSHPASS="${SSHPASS:?set SSHPASS env var}" sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> 'du -sh ${CKPT_DIR}/from-051/* 2>/dev/null; df -h ${CKPT_DIR} | tail -1' 2>&1 | tail -6
