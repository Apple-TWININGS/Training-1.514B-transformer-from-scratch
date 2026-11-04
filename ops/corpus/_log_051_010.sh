#!/bin/bash
set -u
echo '=== 全量日志 ==='
cat /root/_move510.log
echo '=== 010 目标目录 ==='
SSHPASS='9DiP7xBF7jVv' sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com 'ls -la /root/autodl-tmp/from-051 2>/dev/null | head; df -h /root/autodl-tmp | tail -1' 2>&1 | tail -8
