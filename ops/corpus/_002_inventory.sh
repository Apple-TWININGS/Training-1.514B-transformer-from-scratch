#!/bin/bash
set -u
echo '=== 002 df ==='
df -h /root/autodl-tmp / | tail -2
echo '=== 002 一级目录 ==='
du -sh /root/autodl-tmp/* 2>/dev/null | sort -rh | head -18
echo '=== 002 是否已有 500M arms / pretrain500 / code-v20 / corpus-md ==='
ls -1d /root/autodl-tmp/arms /root/autodl-tmp/pretrain500 /root/autodl-tmp/code-v20 /root/autodl-tmp/corpus-md 2>/dev/null
echo '=== 002 corpus-v20 ==='
du -sh /root/autodl-tmp/corpus-v20 2>/dev/null
ls /root/autodl-tmp/corpus-v20 | head -5
echo '=== 002 传输工具 ==='
command -v rsync; command -v sshpass; echo "(空=没有)"
