#!/bin/bash
# 在中文网页主 profile 上验分类器的排序是否有意义（同一档内部的相对顺序）
set -u
PY=${HOME}/miniconda3/bin/python
$PY -u ${HOME}/_edu_classifier.py score \
  --root ${CKPT_DIR}/corpus-v20 \
  --tok ${CKPT_DIR}/tokenizer65k/tokenizer.json \
  --clf ${HOME}/clf/edu.pkl \
  --profiles skypile_worker \
  --max-docs 60000 \
  --samples 20 \
  --out ${HOME}/clf/score_skypile_worker
echo "== done =="
