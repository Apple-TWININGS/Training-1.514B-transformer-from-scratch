#!/bin/bash
set -u
export SSHPASS='9DiP7xBF7jVv'
sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com '
hostname; whoami; pwd
echo "--- /root ---"; ls -d /root/autodl-tmp /root/autodl-fs 2>&1
echo "--- df ---"; df -h | grep -E "Filesystem|md127|overlay"
echo "--- 顶层 ---"; ls -la /root/autodl-tmp 2>&1 | head -20
echo "--- from-019 ---"; du -sh /root/autodl-tmp/from-019 2>&1
'
