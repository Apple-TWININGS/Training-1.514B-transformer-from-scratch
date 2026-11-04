#!/bin/bash
set -u
export SSHPASS='9DiP7xBF7jVv'
T=/root/autodl-tmp
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com "$@"; }
echo '=== 仓库对比（051 vs 010 顶层副本）==='
A=$(cd $T/Training-a-transformer-from-scratch 2>/dev/null && find . -type f | sort)
B=$(R "cd $T/Training-a-transformer-from-scratch 2>/dev/null && find . -type f | sort")
echo "051 仓库文件 $(echo "$A" | grep -c .) · 010 仓库文件 $(echo "$B" | grep -c .)"
echo '--- 051 有而 010 没有的（前 30 个）---'
comm -23 <(echo "$A") <(echo "$B") | head -30
echo "  共 $(comm -23 <(echo "$A") <(echo "$B") | grep -c .) 个"
echo '=== corpus-md 对比 ==='
C=$(cd $T/corpus-md 2>/dev/null && find . -type f | sort)
D=$(R "cd $T/corpus-md 2>/dev/null && find . -type f | sort")
echo "051 $(echo "$C" | grep -c .) · 010 $(echo "$D" | grep -c .)"
echo "051 独有 $(comm -23 <(echo "$C") <(echo "$D") | grep -c .) 个"
