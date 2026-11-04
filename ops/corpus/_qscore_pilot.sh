#!/bin/bash
# 质量分试跑：中文网页四个代表 profile 各抽一点，看分档是否合理（只读语料，不写源文件）
set -u
cd /root
rm -rf /root/qscore_pilot
nohup /root/miniconda3/bin/python -u /root/_quality_score.py \
  --root /root/autodl-tmp/corpus-v20 \
  --profiles skypile_worker,za__00000,zn__00200,news,forum,zh_extra,ic2_news \
  --tok /root/autodl-tmp/tokenizer65k/tokenizer.json \
  --out /root/qscore_pilot \
  --rate 0.002 --score-tokens 900 --samples 60 > /root/_qscore_pilot.log 2>&1 &
echo "pid=$!"
sleep 90
tail -12 /root/_qscore_pilot.log
