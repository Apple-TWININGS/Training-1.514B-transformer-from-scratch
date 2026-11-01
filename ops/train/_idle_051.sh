#!/bin/bash
# 051：确认有没有任务在跑（决定能不能关机）
set -u
echo '== GPU =='
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo '== 训练进程 =='
ps -eo pid,etimes,cmd | grep -E 'python .*(train|smoke)' | grep -v grep || echo '  (无)'
echo '== 盘 =='
df -BG /root/autodl-tmp | tail -1
