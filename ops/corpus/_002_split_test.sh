#!/bin/bash
# 002：小样本试跑 LOC 切桶（2 个 parquet），看是否 OOM/报错
set -u
PY=${HOME}/miniconda3/bin/python
RAW=${CKPT_DIR}/raw/gutenberg_hf/data
SEL=${CKPT_DIR}/gut_sel_test
rm -rf "$SEL"
$PY -u ${HOME}/_gut_locc_split.py --dir "$RAW" --out "$SEL" --limit 2 \
  --caps "P:2138M,Q:718M,D:501M,G:200M,F:100M,T:387M,S:147M,H:534M,A:428M,B:107M"
echo "exit=$?"
du -sh "$SEL"/* 2>/dev/null | sort -hr | head -5
free -g | head -2
