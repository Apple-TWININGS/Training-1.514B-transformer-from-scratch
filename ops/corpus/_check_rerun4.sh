#!/bin/bash
# 002：看重跑进度（_driver2.log）
set -u
echo '== 进程 =='
ps -eo pid,etimes,cmd | grep -E 'miniconda3/bin/python .*_quality_score' | grep -v 'bash -c' || echo '  (无)'
echo '== driver2 日志 =='
tail -8 ${HOME}/qfull/_driver2.log 2>/dev/null || echo '  (无日志)'
echo '== 各目录 =='
for p in news zh_extra skypile_019 skypile_worker; do
  n=$(ls ${HOME}/qfull/$p 2>/dev/null | wc -l)
  echo "  $p: $n 个文件"
done
echo '== cgroup 峰值 =='
cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes 2>/dev/null || cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo '(读不到)'
