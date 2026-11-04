#!/bin/bash
# 002 磁盘构成（决定 v21 落地空间够不够）
set -u
echo '== 数据盘 top =='
du -sh /root/autodl-tmp/* 2>/dev/null | sort -hr | head -15
echo '== corpus-v20 明细 =='
du -sh /root/autodl-tmp/corpus-v20/* 2>/dev/null | sort -hr | head -12
echo '== 盘 =='
df -BG /root/autodl-tmp | tail -1
