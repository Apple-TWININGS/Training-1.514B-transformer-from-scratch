#!/bin/bash
set -u
echo '=== df ==='
df -h ${CKPT_DIR} | tail -2
echo '=== top-level (all) ==='
du -sh ${CKPT_DIR}/* 2>/dev/null | sort -rh
echo '=== df -i ==='
df -i ${CKPT_DIR} | tail -1
