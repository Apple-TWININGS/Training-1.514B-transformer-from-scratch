#!/bin/bash
# 002：收拾重复的 qscore 进程（只留最早的一个）并看进度
set -u
echo '== 进程 =='
ps -eo pid,etimes,cmd | grep -E '_qscore_full|_quality_score' | grep -v grep || echo '(无)'
echo '== 已完成 profile 数 =='
ls -1 ${HOME}/qfull | grep -v '^_' | while read -r d; do [ -f "${HOME}/qfull/$d/report.json" ] && echo "$d"; done | wc -l
echo '== 日志尾 =='
tail -5 ${HOME}/qfull/_driver.log
