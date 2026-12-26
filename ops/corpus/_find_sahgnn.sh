#!/bin/bash
set -u
export SSHPASS="${SSHPASS:?set SSHPASS env var}"
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> "$@"; }
echo '=== 010 上的 sa_hgnn ==='
R 'for p in ${HOME}/sa_hgnn ${CKPT_DIR}/sa_hgnn ${CKPT_DIR}/from-051/sa_hgnn ${CKPT_DIR}/from-019/sa_hgnn; do [ -e $p ] && { echo "存在 $p"; du -sh $p; find $p -type f | wc -l; ls -la $p | head -15; }; done'
echo '=== 010 根下所有目录（找线索）==='
R 'ls -d ${HOME}/*/ 2>/dev/null | head -30; echo ---; ls -d ${CKPT_DIR}/*/ | head -40'
echo '=== 051 上有没有 sa_hgnn ==='
for p in ${HOME}/sa_hgnn ${CKPT_DIR}/sa_hgnn; do [ -e $p ] && { echo "存在 $p"; du -sh $p; }; done
find ${HOME} -maxdepth 3 -name 'sa_hgnn*' -o -maxdepth 3 -name 'PSEUDOCODE.md' 2>/dev/null | head
echo '(051 检查完毕)'
