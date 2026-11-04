#!/bin/bash
set -u
echo '=== 装 sshpass ==='
which sshpass || (apt-get update -qq >/dev/null 2>&1; apt-get install -y sshpass >/dev/null 2>&1; which sshpass)
echo '=== 直连 010 ==='
SSHPASS='9DiP7xBF7jVv' sshpass -e ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 56236 root@connect.nma1.seetacloud.com 'hostname; df -h /root/autodl-tmp | tail -1; nproc' 2>&1
echo '=== 测速 100MB ==='
dd if=/dev/zero of=/root/_spd.bin bs=1M count=100 status=none
time SSHPASS='9DiP7xBF7jVv' sshpass -e scp -o StrictHostKeyChecking=no -P 56236 -C /root/_spd.bin root@connect.nma1.seetacloud.com:/root/autodl-tmp/_spd.bin 2>&1 | tail -3
SSHPASS='9DiP7xBF7jVv' sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com 'ls -l /root/autodl-tmp/_spd.bin; rm -f /root/autodl-tmp/_spd.bin' 2>&1
rm -f /root/_spd.bin
