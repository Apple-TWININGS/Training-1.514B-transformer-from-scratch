#!/bin/bash
set -u
export SSHPASS='9DiP7xBF7jVv'
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com "$@"; }
B=/root/autodl-tmp/from-051
for d in _lesson9 data k12-task _round; do
  echo "════════ $d ════════"
  R "du -sh $B/$d; find $B/$d -type f | wc -l; ls -la $B/$d | head -14"
  echo "---- 文件名样例 ----"
  R "find $B/$d -type f -printf '%s\t%p\n' 2>/dev/null | sort -nr | head -8"
done
