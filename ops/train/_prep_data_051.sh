#!/bin/bash
# 051：建数据/ckpt 目录并解包 SFT 桶
set -u
mkdir -p /root/autodl-tmp/data /root/autodl-tmp/ckpt_arms
cd /root/autodl-tmp/data
if [ -f /root/buckets.tgz ]; then tar -xzf /root/buckets.tgz -C /root/autodl-tmp/data; fi
echo '== data 目录 =='
ls -l /root/autodl-tmp/data | head -20
echo '== 桶数 =='
ls /root/autodl-tmp/data/buckets_dedup/*.jsonl 2>/dev/null | wc -l
echo '== 盘 =='
df -BG /root/autodl-tmp | tail -1
