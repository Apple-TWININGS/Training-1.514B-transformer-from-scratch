#!/bin/bash
# 002：从**本机已有**的 Gutenberg 原始 parquet 重新切桶+分词（不走上传：上行只有 0.15 MB/s）
set -u
PY=/root/miniconda3/bin/python
RAW=/root/autodl-tmp/raw/gutenberg_hf/data
SEL=/root/autodl-tmp/gut_sel
echo '== 原始 parquet =='
ls "$RAW"/*.parquet 2>/dev/null | wc -l
du -sh "$RAW" 2>/dev/null
echo '== 切桶（按 LOC + 字符上限）=='
$PY -u /root/_gut_locc_split.py --dir "$RAW" --out "$SEL" \
  --caps "P:2138M,Q:718M,D:501M,G:200M,F:100M,T:387M,S:147M,H:534M,A:428M,B:107M" 2>&1 | tail -16
echo '== 结果 =='
du -sh "$SEL"/* 2>/dev/null | sort -hr | head
