#!/bin/bash
# 波3（d5/d6）结束后停掉矩阵：用户要给 002 改单卡/加容量，不再跑波4（2026-11-26）
set -u
while true; do
  if [ -f ${HOME}/_sft_d5.done ] && [ -f ${HOME}/_sft_d6.done ]; then
    echo "[$(date '+%F %T')] 波3 已完成，停止矩阵脚本（不跑 d7/d8）"
    pkill -f '_run_matrix_20261126.sh'
    sleep 3
    # 防止矩阵已进入波4：把 d7/d8 进程也清掉（不存在则忽略）
    pkill -f 'sft_d7.pt' 2>/dev/null
    pkill -f 'sft_d8.pt' 2>/dev/null
    touch ${HOME}/_sft_d7.done ${HOME}/_sft_d8.done
    touch ${HOME}/_sft_matrix.done
    echo "[$(date '+%F %T')] 矩阵已停，002 等待硬件调整"
    break
  fi
  if [ -f ${HOME}/_sft_matrix.done ]; then
    echo "[$(date '+%F %T')] 矩阵已结束（可能被其它原因标记）"
    break
  fi
  sleep 30
done
