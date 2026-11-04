#!/bin/bash
# 002 上训练教育价值分类器（小规模起步，先看 AUC 与样本是否合理）
set -u
PY=/root/miniconda3/bin/python
mkdir -p /root/clf
cd /root
$PY -u /root/_edu_classifier.py train \
  --root /root/autodl-tmp/corpus-v20 \
  --tok /root/autodl-tmp/tokenizer65k/tokenizer.json \
  --pos wiki_zh,md_book,md_law,math_web,add_1027 \
  --pos-per-profile 4000 \
  --neg-docs /root/qscore_web1pct/docs.jsonl \
  --neg-thresh 0.947 \
  --neg-max 8000 \
  --tokens 1000 \
  --epochs 2 \
  --out /root/clf/edu.pkl \
  --report /root/clf/train.json
echo "== done =="
