#!/bin/bash
set -u
export SSHPASS="${SSHPASS:?set SSHPASS env var}"
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> "$@"; }
echo '════ 051 ${HOME}/xlarchive 概览 ════'
du -sh ${HOME}/xlarchive; find ${HOME}/xlarchive -maxdepth 1 -mindepth 1 | head -20
echo '--- 内容 ---'
du -sh ${HOME}/xlarchive/* 2>/dev/null | sort -hr | head -25
echo '--- 文件数 ---'
find ${HOME}/xlarchive -type f | wc -l
echo '════ 051 ${HOME}/det_check ════'
du -sh ${HOME}/det_check; find ${HOME}/det_check -maxdepth 1 -mindepth 1 | head -10
echo '════ 051 ${HOME}/farr, tf-logs ════'
ls -la ${HOME}/farr ${HOME}/tf-logs 2>/dev/null | head -12
echo '════ 010 是否已有 xlarchive / det_check ════'
R 'ls -d ${HOME}/xlarchive ${HOME}/det_check 2>/dev/null || echo "(010 没有)"; df -BG ${CKPT_DIR} | tail -1; df -BG / | tail -1'
