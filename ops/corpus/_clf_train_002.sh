#!/bin/bash
# 002 上训练教育价值分类器（小规模起步，先看 AUC 与样本是否合理）
set -u
PY=${HOME}/miniconda3/bin/python
mkdir -p ${HOME}/clf
cd ${HOME}
$PY -u ${HOME}/_edu_classifier.py train \
  --root ${CKPT_DIR}/corpus-v20 \
  --tok ${CKPT_DIR}/tokenizer65k/tokenizer.json \
  --pos wiki_zh,md_book,md_law,math_web,add_1027 \
  --pos-per-profile 4000 \
  --neg-docs ${HOME}/qscore_web1pct/docs.jsonl \
  --neg-thresh 0.947 \
  --neg-max 8000 \
  --tokens 1000 \
  --epochs 2 \
  --out ${HOME}/clf/edu.pkl \
  --report ${HOME}/clf/train.json
echo "== done =="
