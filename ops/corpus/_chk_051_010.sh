#!/bin/bash
set -u
echo '=== 进程 ==='
pgrep -af '_move_051_to_010|rsync' || echo '(无进程)'
echo '=== 日志 ==='
ls -l /root/_move510.log 2>/dev/null || echo '(没日志)'
tail -20 /root/_move510.log 2>/dev/null
echo '=== 010 已到 ==='
SSHPASS='9DiP7xBF7jVv' sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com 'du -sh /root/autodl-tmp/from-051/* 2>/dev/null; df -h /root/autodl-tmp | tail -1' 2>&1 | tail -6
