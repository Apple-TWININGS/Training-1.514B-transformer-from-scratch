#!/bin/bash
set -u
T=/root/autodl-tmp
echo '=== df ==='
df -h $T | tail -1
echo '=== 顶层 ==='
du -sh $T/* 2>/dev/null | sort -hr | head -25
echo '=== 总 ==='
du -sh $T 2>/dev/null
echo '=== 文件数 ==='
find $T -type f 2>/dev/null | wc -l
