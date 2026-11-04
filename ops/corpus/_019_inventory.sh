#!/bin/bash
# 清盘前盘点：019 上 /root/autodl-tmp 每个目录/文件多大
set -u
echo '=== df ==='
df -h / /root/autodl-tmp | tail -2
echo '=== 顶层（按大小） ==='
du -sh /root/autodl-tmp/* 2>/dev/null | sort -hr | head -40
echo '=== 总计 ==='
du -sh /root/autodl-tmp 2>/dev/null | tail -1
