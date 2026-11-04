#!/bin/bash
# Work（worker 机）：先看清它上面有什么
set -u
echo '== 主机 =='
hostname; whoami; uname -a | cut -c1-80
echo '== 用户目录 =='
ls -la ~ 2>/dev/null | head -25
echo '== 是否有仓库/权重 =='
ls -d ~/repo ~/checkpoints ~/Training-a-transformer-from-scratch 2>/dev/null
find ~ -maxdepth 3 -name 'M500L_S*.pt' -o -maxdepth 3 -name 'm250*.pt' -o -maxdepth 3 -name 'webchat*.py' 2>/dev/null | head -20
echo '== 监听端口 =='
(ss -ltnp 2>/dev/null || netstat -ltnp 2>/dev/null) | head -15
echo '== 盘 =='
df -h ~ | tail -2
