#!/bin/bash
set -u
echo '=== 051 搬运进程 ==='
pgrep -af '_move_051|rsync' | grep -v pgrep || echo '(已结束)'
echo '=== 日志尾 ==='
tail -25 /root/_move510.log
echo '=== 010 容量 ==='
SSHPASS='9DiP7xBF7jVv' sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com 'df -BG /root/autodl-tmp | tail -1; du -sh /root/autodl-tmp/from-051/* 2>/dev/null | sort -hr | head -12' 2>&1 | tail -16
