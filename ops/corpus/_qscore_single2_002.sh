#!/bin/bash
# 002：按「python 进程」精确匹配清掉重复的 qscore（避免 pkill -f 把自己这条 bash -c 也杀掉）
set -u
list=$(ps -eo pid,cmd | grep -E 'miniconda3/bin/python .*(_qscore_full|_quality_score)' | grep -v 'bash -c' | awk '{print $1}')
echo "待杀: $list"
for p in $list; do kill -9 "$p" 2>/dev/null || true; done
sleep 2
echo '== 杀后 =='
ps -eo pid,cmd | grep -E 'miniconda3/bin/python .*(_qscore_full|_quality_score)' | grep -v 'bash -c' || echo '(已清空)'
echo '== 已完成 profile =='
ls -1 ${HOME}/qfull | grep -v '^_' | while read -r d; do [ -f "${HOME}/qfull/$d/report.json" ] && echo "$d"; done | wc -l
echo '== 起一个 =='
cd ${HOME}
setsid nohup ${HOME}/miniconda3/bin/python -u ${HOME}/_qscore_full.py >> ${HOME}/qfull/_driver.log 2>&1 < /dev/null &
echo "pid $!"
sleep 20
tail -4 ${HOME}/qfull/_driver.log
ps -eo pid,cmd | grep -E 'miniconda3/bin/python .*_quality_score' | grep -v 'bash -c' | head -3
