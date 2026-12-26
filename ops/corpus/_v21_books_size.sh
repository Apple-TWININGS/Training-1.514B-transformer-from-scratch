#!/bin/bash
# 002：guten_books 已到字节数（和本地目标对比）
set -u
ls -l ${CKPT_DIR}/corpus-v21/guten_books/ 2>/dev/null | tail -n +2 | awk '{printf "  %-26s %12d\n", $9, $5}'
du -sh ${CKPT_DIR}/corpus-v21/guten_books 2>/dev/null
df -BG ${CKPT_DIR} | tail -1
