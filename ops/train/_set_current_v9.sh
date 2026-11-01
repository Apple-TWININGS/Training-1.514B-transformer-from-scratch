#!/bin/bash
set -u
T=/root/autodl-tmp
ln -sfn $T/corpus-v9 $T/corpus-current
echo "corpus-current -> $(readlink $T/corpus-current)"
echo "（v10 残余率 PENDING，暂不上线）"
df -h $T | tail -1
