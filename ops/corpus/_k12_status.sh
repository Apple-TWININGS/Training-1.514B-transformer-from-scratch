#!/bin/bash
set -u
export SSHPASS="${SSHPASS:?set SSHPASS env var}"
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> "$@"; }
echo '════ 051 ${HOME} 下各目录大小 ════'
du -sh ${HOME}/*/ 2>/dev/null | sort -hr | head -30
echo '════ 051 系统盘占用 ════'
df -h / | tail -1
echo '════ 010 k12 抽取状态 ════'
R 'pgrep -af _k12_extract | grep -v pgrep || echo "(已结束)"; tail -6 ${HOME}/_k12_run.log'
echo '════ 010 k12 产物 ════'
R 'ls -l ${CKPT_DIR}/k12_out/ 2>/dev/null; head -c 900 ${CKPT_DIR}/k12_out/report.json 2>/dev/null'
echo '════ 010 盘 ════'
R 'df -BG ${CKPT_DIR} | tail -1'
