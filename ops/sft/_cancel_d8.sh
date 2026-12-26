#!/bin/bash
# 监控并取消 d8 对照臂（2026-11-26 用户决定：不再跑新对照臂，节省时间/硬盘）
# 一旦 d8 的训练进程出现就杀掉，并 touch done 标记让矩阵继续汇总。
while true; do
  if pgrep -f "sft_d8.pt" > /dev/null; then
    echo "[$(date '+%F %T')] 发现 d8 训练进程，按计划取消"
    pkill -f "sft_d8.pt"
    sleep 5
    touch ${HOME}/_sft_d8.done
    echo "[$(date '+%F %T')] 已取消 d8 并写入 done 标记"
    break
  fi
  if [ -f ${HOME}/_sft_matrix.done ]; then
    echo "[$(date '+%F %T')] 矩阵已结束，d8 无需取消"
    break
  fi
  sleep 30
done
