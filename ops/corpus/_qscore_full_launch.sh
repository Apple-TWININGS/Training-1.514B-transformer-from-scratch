#!/bin/bash
# 启动 002 上的 100% 质量分重扫（setsid nohup，脱离 ssh 会话）
set -u
LOG=${HOME}/qfull/_driver.log
mkdir -p ${HOME}/qfull
cd ${HOME}
setsid nohup ${HOME}/miniconda3/bin/python -u ${HOME}/_qscore_full.py \
    >> "$LOG" 2>&1 < /dev/null &
echo "已启动 pid $!"
sleep 25
echo '---- 日志 ----'
tail -6 "$LOG"
echo '---- 进程 ----'
pgrep -af _qscore_full | grep -v pgrep | head -3
pgrep -af _quality_score | grep -v pgrep | head -3
