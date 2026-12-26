#!/bin/bash
set -u
echo '=== 002 df ==='
df -h ${CKPT_DIR} / | tail -2
echo '=== 002 一级目录 ==='
du -sh ${CKPT_DIR}/* 2>/dev/null | sort -rh | head -18
echo '=== 002 是否已有 500M arms / pretrain500 / code-v20 / corpus-md ==='
ls -1d ${CKPT_DIR}/arms ${CKPT_DIR}/pretrain500 ${CKPT_DIR}/code-v20 ${CKPT_DIR}/corpus-md 2>/dev/null
echo '=== 002 corpus-v20 ==='
du -sh ${CKPT_DIR}/corpus-v20 2>/dev/null
ls ${CKPT_DIR}/corpus-v20 | head -5
echo '=== 002 传输工具 ==='
command -v rsync; command -v sshpass; echo "(空=没有)"
