#!/bin/bash
# 051：建数据/ckpt 目录并解包 SFT 桶
set -u
mkdir -p ${CKPT_DIR}/data ${CKPT_DIR}/ckpt_arms
cd ${CKPT_DIR}/data
if [ -f ${HOME}/buckets.tgz ]; then tar -xzf ${HOME}/buckets.tgz -C ${CKPT_DIR}/data; fi
echo '== data 目录 =='
ls -l ${CKPT_DIR}/data | head -20
echo '== 桶数 =='
ls ${CKPT_DIR}/data/buckets_dedup/*.jsonl 2>/dev/null | wc -l
echo '== 盘 =='
df -BG ${CKPT_DIR} | tail -1
