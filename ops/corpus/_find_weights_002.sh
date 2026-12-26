#!/bin/bash
# 002：找 M500L / N336 权重，看看能不能让 051 直接拉（云间比家用上行快）
set -u
echo '== 找 M500L / N336 / 500M 权重 =='
find ${CKPT_DIR} -maxdepth 3 -type f \( -iname '*M500L*' -o -iname '*N336*' -o -iname 'M500*.pt' \) 2>/dev/null | while read -r f; do
  printf '  %8.2f GB  %s\n' "$(echo "scale=2; $(stat -c %s "$f")/1000000000" | bc)" "$f"
done
echo '== models 目录 =='
ls -l ${CKPT_DIR}/models 2>/dev/null | head -20
echo '== pretrain500_019 =='
ls -l ${CKPT_DIR}/pretrain500_019 2>/dev/null | head -10
