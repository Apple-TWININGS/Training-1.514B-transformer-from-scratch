#!/bin/bash
set -u
echo '---- k12 进程 ----'
pgrep -af _k12_extract | grep -v pgrep || echo '(已结束)'
echo '---- 摘要 ----'
/root/miniconda3/bin/python /root/_k12_report.py /root/autodl-tmp/k12_out
echo '---- 产物 ----'
ls -l /root/autodl-tmp/k12_out/ | head
du -sh /root/autodl-tmp/k12_out
echo '---- 盘 ----'
df -BG /root/autodl-tmp | tail -1
