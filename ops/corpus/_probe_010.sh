#!/bin/bash
set -u
export SSHPASS="${SSHPASS:?set SSHPASS env var}"
sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> '
hostname; whoami; pwd
echo "--- ${HOME} ---"; ls -d ${CKPT_DIR} ${HOME}/autodl-fs 2>&1
echo "--- df ---"; df -h | grep -E "Filesystem|md127|overlay"
echo "--- 顶层 ---"; ls -la ${CKPT_DIR} 2>&1 | head -20
echo "--- from-019 ---"; du -sh ${CKPT_DIR}/from-019 2>&1
'
