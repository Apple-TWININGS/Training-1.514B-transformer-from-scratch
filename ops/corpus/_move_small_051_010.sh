#!/bin/bash
set -u
export SSHPASS='9DiP7xBF7jVv'
T=/root/autodl-tmp
OUT=/root/autodl-tmp/from-051
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com "$@"; }
R "mkdir -p $OUT"
echo '=== 010 现状 ==='; R 'df -BG /root/autodl-tmp | tail -1'
echo '=== 010 顶层已有什么 ==='; R 'ls -d /root/autodl-tmp/*/ 2>/dev/null | head -20'
for d in hf fenv tok; do
  [ -e "$T/$d" ] || continue
  echo "--- $d ($(du -sh $T/$d | cut -f1)) ---"
  rsync -a --ignore-existing -e "sshpass -e ssh -o StrictHostKeyChecking=no -p 56236" "$T/$d" "root@connect.nma1.seetacloud.com:$OUT/" 2>&1 | tail -2
  A=$(du -sb "$T/$d" | cut -f1); B=$(R "du -sb $OUT/$d 2>/dev/null | cut -f1" | tr -d '\r')
  echo "    051 $A · 010 $B"
done
echo '=== 010 最终 ==='; R 'df -BG /root/autodl-tmp | tail -1'
