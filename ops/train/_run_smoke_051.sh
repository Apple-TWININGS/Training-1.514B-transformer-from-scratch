#!/bin/bash
# 051：跑 1B 单卡 smoke
set -u
cd ${HOME}/repo || { echo '缺 ${HOME}/repo'; exit 1; }
export PYTHONPATH=${HOME}/repo
${HOME}/miniconda3/bin/python -u ${HOME}/repo/ops/train/_smoke_1b_051.py --steps 15 --bs 2 --seq 2048 2>&1 | tail -30
