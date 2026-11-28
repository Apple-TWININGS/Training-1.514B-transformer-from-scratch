#!/bin/bash
echo "== 磁盘 =="
df -h / /root/autodl-tmp 2>/dev/null | tail -3
echo "== autodl-tmp 顶层 =="
du -sh /root/autodl-tmp/* 2>/dev/null | sort -h | tail -25
echo "== /root 顶层 =="
du -sh /root/* 2>/dev/null | sort -h | tail -12
echo "== 大文件 top40 >500M =="
find /root/autodl-tmp -maxdepth 5 -type f -size +500M -printf "%10s %TY-%Tm-%Td %TH:%TM %p\n" 2>/dev/null | sort -n | tail -40
echo "== 旧日志 >50M =="
find /root /root/autodl-tmp -maxdepth 3 -type f \( -name "*.log" -o -name "*.out" \) -size +50M -printf "%10s %TY-%Tm-%Td %p\n" 2>/dev/null | sort -n | tail -15
echo "== /tmp =="
du -sh /tmp/* 2>/dev/null | sort -h | tail -8
echo "== python/conda =="
which python python3 conda 2>/dev/null
ls -d /opt/conda /usr/local/miniconda3 /root/.venv /root/autodl-tmp/Training-a-transformer-from-scratch/.venv 2>/dev/null
find / -maxdepth 4 -name "python3*" -type f 2>/dev/null | head -5
