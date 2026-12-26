#!/bin/bash
# 002：清掉所有 qscore 进程（重复的会同时写同一个 out 目录），然后只起一个
set -u
echo '== 杀前 =='
ps -eo pid,etimes,cmd | grep -E '_qscore_full|_quality_score' | grep -v grep || echo '(无)'
pkill -f '_qscore_full.py' 2>/dev/null || true
pkill -f '_quality_score.py' 2>/dev/null || true
sleep 3
pkill -9 -f '_quality_score.py' 2>/dev/null || true
echo '== 杀后 =='
ps -eo pid,cmd | grep -E '_qscore_full|_quality_score' | grep -v grep || echo '(已清空)'
echo '== 已完成 =='
ls -1 ${HOME}/qfull | grep -v '^_' | while read -r d; do [ -f "${HOME}/qfull/$d/report.json" ] && echo "$d"; done | wc -l
echo '== 重起一个 =='
cd ${HOME}
setsid nohup ${HOME}/miniconda3/bin/python -u ${HOME}/_qscore_full.py >> ${HOME}/qfull/_driver.log 2>&1 < /dev/null &
echo "pid $!"
sleep 15
tail -3 ${HOME}/qfull/_driver.log
