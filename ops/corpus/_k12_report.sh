#!/bin/bash
set -u
echo '---- k12 进程 ----'
pgrep -af _k12_extract | grep -v pgrep || echo '(已结束)'
echo '---- 摘要 ----'
${HOME}/miniconda3/bin/python ${HOME}/_k12_report.py ${CKPT_DIR}/k12_out
echo '---- 产物 ----'
ls -l ${CKPT_DIR}/k12_out/ | head
du -sh ${CKPT_DIR}/k12_out
echo '---- 盘 ----'
df -BG ${CKPT_DIR} | tail -1
