#!/bin/bash
# 质量分试跑：中文网页四个代表 profile 各抽一点，看分档是否合理（只读语料，不写源文件）
set -u
cd ${HOME}
rm -rf ${HOME}/qscore_pilot
nohup ${HOME}/miniconda3/bin/python -u ${HOME}/_quality_score.py \
  --root ${CKPT_DIR}/corpus-v20 \
  --profiles skypile_worker,za__00000,zn__00200,news,forum,zh_extra,ic2_news \
  --tok ${CKPT_DIR}/tokenizer65k/tokenizer.json \
  --out ${HOME}/qscore_pilot \
  --rate 0.002 --score-tokens 900 --samples 60 > ${HOME}/_qscore_pilot.log 2>&1 &
echo "pid=$!"
sleep 90
tail -12 ${HOME}/_qscore_pilot.log
