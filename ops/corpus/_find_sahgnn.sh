#!/bin/bash
set -u
export SSHPASS='9DiP7xBF7jVv'
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com "$@"; }
echo '=== 010 上的 sa_hgnn ==='
R 'for p in /root/sa_hgnn /root/autodl-tmp/sa_hgnn /root/autodl-tmp/from-051/sa_hgnn /root/autodl-tmp/from-019/sa_hgnn; do [ -e $p ] && { echo "存在 $p"; du -sh $p; find $p -type f | wc -l; ls -la $p | head -15; }; done'
echo '=== 010 根下所有目录（找线索）==='
R 'ls -d /root/*/ 2>/dev/null | head -30; echo ---; ls -d /root/autodl-tmp/*/ | head -40'
echo '=== 051 上有没有 sa_hgnn ==='
for p in /root/sa_hgnn /root/autodl-tmp/sa_hgnn; do [ -e $p ] && { echo "存在 $p"; du -sh $p; }; done
find /root -maxdepth 3 -name 'sa_hgnn*' -o -maxdepth 3 -name 'PSEUDOCODE.md' 2>/dev/null | head
echo '(051 检查完毕)'
