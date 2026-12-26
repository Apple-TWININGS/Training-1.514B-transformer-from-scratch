#!/bin/bash
# 002 磁盘构成（决定 v21 落地空间够不够）
set -u
echo '== 数据盘 top =='
du -sh ${CKPT_DIR}/* 2>/dev/null | sort -hr | head -15
echo '== corpus-v20 明细 =='
du -sh ${CKPT_DIR}/corpus-v20/* 2>/dev/null | sort -hr | head -12
echo '== 盘 =='
df -BG ${CKPT_DIR} | tail -1
