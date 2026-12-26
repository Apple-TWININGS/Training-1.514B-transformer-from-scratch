#!/bin/bash
# 我重复点了 launch 脚本，002 上跑了两份。杀掉后启动的那份（88161 及其子进程），保留先启动的 88019。
set -u
echo '---- 杀前 ----'
pgrep -af '_qscore_full|_quality_score' | grep -v pgrep
kill -TERM 88161 88163 2>/dev/null
sleep 3
kill -9 88163 2>/dev/null
echo '---- 杀后 ----'
pgrep -af '_qscore_full|_quality_score' | grep -v pgrep || echo '(全没了)'
echo '---- ${HOME}/qfull/forum 现状 ----'
ls -l ${HOME}/qfull/forum 2>/dev/null
