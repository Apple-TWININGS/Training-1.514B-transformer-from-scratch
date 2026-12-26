#!/bin/bash
# 002：找 PDF 书库（决定 OCR 能不能在云机上跑）
set -u
echo '== 找大 PDF =='
find ${CKPT_DIR} -maxdepth 3 -type d -name '_语料_*' 2>/dev/null | head
find ${CKPT_DIR} -maxdepth 2 -iname '*.pdf' 2>/dev/null | head -5
echo '== 各目录里 pdf 数量（前 10 个目录）=='
for d in ${CKPT_DIR}/*/; do
  n=$(find "$d" -maxdepth 4 -iname '*.pdf' 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] && echo "  $n  $d"
done | sort -rn | head -10
echo '== raw 目录 =='
ls ${CKPT_DIR}/raw 2>/dev/null | head
du -sh ${CKPT_DIR}/_raw_physics 2>/dev/null
find ${CKPT_DIR}/_raw_physics -maxdepth 2 -iname '*.pdf' 2>/dev/null | wc -l
