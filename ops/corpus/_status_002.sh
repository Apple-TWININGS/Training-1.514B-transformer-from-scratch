#!/bin/bash
# 002 状态：磁盘、质量分扫描进度、GPU
set -u
echo '==== 盘 ===='; df -BG / /root/autodl-tmp | tail -2
echo '==== 负载 ===='; uptime
echo '==== 质量分 1% 扫描 ===='
pgrep -af _quality_score | grep -v pgrep | head -5 || echo '(没在跑)'
ls -l /root/qscore_web1pct/ 2>/dev/null | head
tail -5 /root/_qscore_web1pct.log 2>/dev/null
echo '==== GPU ===='
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo '(无 GPU)'
echo '==== v21 相关 ===='
ls -d /root/v21_src/* 2>/dev/null | head
du -sh /root/v21_src 2>/dev/null
