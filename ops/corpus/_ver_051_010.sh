#!/bin/bash
set -u
export SSHPASS='9DiP7xBF7jVv'
T=/root/autodl-tmp
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com "$@"; }
echo '=== 逐目录核对（051 vs 010）==='
printf '%-38s %10s %10s %8s %8s\n' 目录 051字节 010字节 051文件 010文件
for d in data _lesson9 k12-task _round posttrain-sft-notes posttrain posttrain-classics posttrain-classics2 sft-bulk sft-lr15 sft-eos sft-eos-a15 repeat-cpt baseline-smoke hf fenv tok Training-a-transformer-from-scratch corpus-md; do
  [ -e "$T/$d" ] || continue
  A=$(du -sb "$T/$d" 2>/dev/null | cut -f1); AF=$(find "$T/$d" -type f 2>/dev/null | wc -l)
  B=$(R "du -sb $T/from-051/$d 2>/dev/null | cut -f1" | tr -d '\r'); BF=$(R "find $T/from-051/$d -type f 2>/dev/null | wc -l" | tr -d '\r')
  printf '%-38s %10s %10s %8s %8s\n' "$d" "${A:-0}" "${B:-0}" "$AF" "${BF:-0}"
done
echo '=== 051 剩余顶层 ==='
du -sh $T/* 2>/dev/null | sort -hr | head -10
