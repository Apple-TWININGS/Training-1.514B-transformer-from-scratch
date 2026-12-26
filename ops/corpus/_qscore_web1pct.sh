#!/bin/bash
set -u
cd ${HOME}
P="skypile_worker,skypile_019,zh_extra,news,md_news,forum,ic2_news"
P="$P,za__00000,za__00200,za__00400,za__00600,za__00800,za__01000,za__01200,za__01400,za__01600,za__01800"
P="$P,zn__00000,zn__00200,zn__00400,zn__00600"
rm -rf ${HOME}/qscore_web1pct
nohup ${HOME}/miniconda3/bin/python -u ${HOME}/_quality_score.py \
  --root ${CKPT_DIR}/corpus-v20 \
  --profiles "$P" \
  --tok ${CKPT_DIR}/tokenizer65k/tokenizer.json \
  --out ${HOME}/qscore_web1pct \
  --rate 0.01 --score-tokens 1200 --samples 400 \
  > ${HOME}/_qscore_web1pct.log 2>&1 &
echo "已启动，pid $!"
