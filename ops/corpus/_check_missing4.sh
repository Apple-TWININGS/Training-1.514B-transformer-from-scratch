#!/bin/bash
# 002：看那 4 个缺 report 的 profile 到底做到哪一步了
set -u
for p in news skypile_019 skypile_worker zh_extra; do
  echo "== $p =="
  ls -l "${HOME}/qfull/$p" 2>/dev/null | tail -n +2 | awk '{printf "   %-16s %12d\n", $9, $5}'
done
echo '== driver 日志里这 4 个的记录 =='
grep -E 'news|skypile_019|skypile_worker|zh_extra' ${HOME}/qfull/_driver.log | tail -12
