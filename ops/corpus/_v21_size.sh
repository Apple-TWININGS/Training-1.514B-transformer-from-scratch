#!/bin/bash
# 002：看 v21 目录已经收到多少 + 盘
set -u
du -sh ${CKPT_DIR}/corpus-v21/* 2>/dev/null
ls -l ${CKPT_DIR}/corpus-v21/guten_phil/ 2>/dev/null | tail -n +2
df -BG ${CKPT_DIR} | tail -1
