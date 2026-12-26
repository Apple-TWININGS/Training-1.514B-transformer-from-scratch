#!/bin/bash
# 002 当前占用速查：owners / GPU / 进程 / 日志
echo "===== 002 status $(date '+%F %T') ====="
echo "-- owner marker:"; cat ${HOME}/_002_OWNER 2>/dev/null || echo "(未登记)"
echo "-- GPU:"; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "-- compute apps:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
echo "-- 活跃训练/评测:"; ps -eo pid,etime,pcpu,cmd | grep -E '_sft_from|_board610|_eval_|train_visual|_run_002' | grep -v grep | head -6
echo "-- 最近日志:"
for f in ${HOME}/_sft_balance-tool-b100-lr2.5e-6.log ${HOME}/_sft_balanced-v1-b100-lr2.5e-6.log ${HOME}/_eval_tp_fixed.log; do
  [ -f "$f" ] && echo "  [$f] $(tail -1 "$f" 2>/dev/null | cut -c1-110)"
done
