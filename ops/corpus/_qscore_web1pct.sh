#!/bin/bash
set -u
cd /root
P="skypile_worker,skypile_019,zh_extra,news,md_news,forum,ic2_news"
P="$P,za__00000,za__00200,za__00400,za__00600,za__00800,za__01000,za__01200,za__01400,za__01600,za__01800"
P="$P,zn__00000,zn__00200,zn__00400,zn__00600"
rm -rf /root/qscore_web1pct
nohup /root/miniconda3/bin/python -u /root/_quality_score.py \
  --root /root/autodl-tmp/corpus-v20 \
  --profiles "$P" \
  --tok /root/autodl-tmp/tokenizer65k/tokenizer.json \
  --out /root/qscore_web1pct \
  --rate 0.01 --score-tokens 1200 --samples 400 \
  > /root/_qscore_web1pct.log 2>&1 &
echo "已启动，pid $!"
