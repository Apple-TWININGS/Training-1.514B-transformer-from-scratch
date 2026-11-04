#!/bin/bash
# 在中文网页主 profile 上验分类器的排序是否有意义（同一档内部的相对顺序）
set -u
PY=/root/miniconda3/bin/python
$PY -u /root/_edu_classifier.py score \
  --root /root/autodl-tmp/corpus-v20 \
  --tok /root/autodl-tmp/tokenizer65k/tokenizer.json \
  --clf /root/clf/edu.pkl \
  --profiles skypile_worker \
  --max-docs 60000 \
  --samples 20 \
  --out /root/clf/score_skypile_worker
echo "== done =="
