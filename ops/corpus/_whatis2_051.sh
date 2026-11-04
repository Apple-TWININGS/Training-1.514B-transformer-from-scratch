#!/bin/bash
set -u
export SSHPASS='9DiP7xBF7jVv'
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com "$@"; }
B=/root/autodl-tmp/from-051
echo '=== _lesson9 全部非 .pt 文件 ==='
R "find $B/_lesson9 -maxdepth 1 -type f ! -name '*.pt' -printf '%10s %f\n' | sort -k2"
echo '=== _lesson9 的 report.json 内容 ==='
R "for f in $B/_lesson9/*.report.json; do echo \"--- \$f\"; head -c 400 \$f; echo; done"
echo '=== _round/run.log ==='
R "cat $B/_round/run.log"
echo '=== _round 的 pt report ==='
R "cat $B/_round/T_safe.pt.report.json; echo; cat $B/_round/T_tool.pt.report.json"
echo '=== k12-task 目录树（只到第三层）==='
R "find $B/k12-task/pdf -maxdepth 3 -type d | head -40"
echo '=== k12-task 文件类型统计 ==='
R "find $B/k12-task -type f | sed 's/.*\.//' | sort | uniq -c | sort -nr | head"
echo '=== data 结构 ==='
R "find $B/data -maxdepth 3 -type d; echo '--- train.json 头 ---'; head -c 500 $B/data/didi-detection/dataset/dataset_release/train.json"
