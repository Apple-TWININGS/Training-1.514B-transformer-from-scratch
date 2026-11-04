#!/bin/bash
# 删除前留档：把这 5 项的完整清单打出来（文件名/大小/mtime），再删。
set -u
T=/root/autodl-tmp
for d in models n336 hw5 _lesson; do
  echo "=== $d ==="
  du -sh $T/$d 2>/dev/null
  find $T/$d -maxdepth 1 -mindepth 1 -printf '%y %10s %TY-%Tm-%Td %p\n' 2>/dev/null | sort -k2 -nr | head -20
  echo "  文件数: $(find $T/$d -type f 2>/dev/null | wc -l)"
done
echo '=== _oldresults.tar ==='
ls -l $T/_oldresults.tar 2>/dev/null
echo '=== 删前 df ==='
df -h $T | tail -1
