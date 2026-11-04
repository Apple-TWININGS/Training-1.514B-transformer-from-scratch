#!/bin/bash
set -u
export SSHPASS='9DiP7xBF7jVv'
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com "$@"; }
echo '════ 051 /root 下各目录大小 ════'
du -sh /root/*/ 2>/dev/null | sort -hr | head -30
echo '════ 051 系统盘占用 ════'
df -h / | tail -1
echo '════ 010 k12 抽取状态 ════'
R 'pgrep -af _k12_extract | grep -v pgrep || echo "(已结束)"; tail -6 /root/_k12_run.log'
echo '════ 010 k12 产物 ════'
R 'ls -l /root/autodl-tmp/k12_out/ 2>/dev/null; head -c 900 /root/autodl-tmp/k12_out/report.json 2>/dev/null'
echo '════ 010 盘 ════'
R 'df -BG /root/autodl-tmp | tail -1'
