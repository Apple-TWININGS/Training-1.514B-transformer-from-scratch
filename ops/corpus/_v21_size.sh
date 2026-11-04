#!/bin/bash
# 002：看 v21 目录已经收到多少 + 盘
set -u
du -sh /root/autodl-tmp/corpus-v21/* 2>/dev/null
ls -l /root/autodl-tmp/corpus-v21/guten_phil/ 2>/dev/null | tail -n +2
df -BG /root/autodl-tmp | tail -1
