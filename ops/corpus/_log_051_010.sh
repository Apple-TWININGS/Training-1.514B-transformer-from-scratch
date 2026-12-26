#!/bin/bash
set -u
echo '=== 全量日志 ==='
cat ${HOME}/_move510.log
echo '=== 010 目标目录 ==='
SSHPASS="${SSHPASS:?set SSHPASS env var}" sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> 'ls -la ${CKPT_DIR}/from-051 2>/dev/null | head; df -h ${CKPT_DIR} | tail -1' 2>&1 | tail -8
