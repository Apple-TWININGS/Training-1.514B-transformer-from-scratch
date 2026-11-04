#!/bin/bash
set -u
echo '=== 1% 扫描进程 ==='
pgrep -af _quality_score.py | grep -v pgrep || echo '(已结束)'
echo '=== 日志尾 ==='
tail -15 /root/_qscore_web1pct.log 2>/dev/null
echo '=== 产物 ==='
ls -l /root/qscore_web1pct/ 2>/dev/null | head
echo '=== report.json ==='
head -c 2500 /root/qscore_web1pct/report.json 2>/dev/null
