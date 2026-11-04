#!/bin/bash
# 002：正式切桶（后台跑，日志落盘）
set -u
PY=/root/miniconda3/bin/python
RAW=/root/autodl-tmp/raw/gutenberg_hf/data
SEL=/root/autodl-tmp/gut_sel
rm -rf "$SEL"
mkdir -p "$SEL"
cd /root
setsid nohup $PY -u /root/_gut_locc_split.py --dir "$RAW" --out "$SEL" \
  --caps "P:2138M,Q:718M,D:501M,G:200M,F:100M,T:387M,S:147M,H:534M,A:428M,B:107M" \
  > /root/_split_002.log 2>&1 < /dev/null &
echo "pid $!"
sleep 90
tail -6 /root/_split_002.log
du -sh "$SEL"/* 2>/dev/null | sort -hr | head -4
