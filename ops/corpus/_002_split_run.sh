#!/bin/bash
# 002：正式切桶（后台跑，日志落盘）
set -u
PY=${HOME}/miniconda3/bin/python
RAW=${CKPT_DIR}/raw/gutenberg_hf/data
SEL=${CKPT_DIR}/gut_sel
rm -rf "$SEL"
mkdir -p "$SEL"
cd ${HOME}
setsid nohup $PY -u ${HOME}/_gut_locc_split.py --dir "$RAW" --out "$SEL" \
  --caps "P:2138M,Q:718M,D:501M,G:200M,F:100M,T:387M,S:147M,H:534M,A:428M,B:107M" \
  > ${HOME}/_split_002.log 2>&1 < /dev/null &
echo "pid $!"
sleep 90
tail -6 ${HOME}/_split_002.log
du -sh "$SEL"/* 2>/dev/null | sort -hr | head -4
