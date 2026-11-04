#!/bin/bash
# 019 → 010 直连测速（先传一个 100MB 的样本，再决定全量）
set -u
H=connect.nma1.seetacloud.com
P=56236
export SSHPASS='9DiP7xBF7jVv'
mkdir -p /root/_mv_test
if [ ! -f /root/_mv_test/blob.bin ]; then
  head -c 104857600 /dev/urandom > /root/_mv_test/blob.bin
fi
echo '=== 目标机信息（顺便验通） ==='
sshpass -e ssh -p $P -o StrictHostKeyChecking=no -o ConnectTimeout=20 root@$H 'hostname; df -h /root/autodl-tmp | tail -1' 2>&1 | tail -3
echo '=== 测速 100MB ==='
t0=$(date +%s)
sshpass -e rsync -a --no-compress -e "ssh -p $P -o StrictHostKeyChecking=no" /root/_mv_test/blob.bin root@$H:/root/autodl-tmp/_mv_test/ 2>&1 | tail -2
t1=$(date +%s)
echo "耗时 $((t1-t0))s"
