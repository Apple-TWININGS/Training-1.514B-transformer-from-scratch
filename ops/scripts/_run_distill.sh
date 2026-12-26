#!/bin/bash
set -u
export DEEPSEEK_API_KEY="$(cat ${HOME}/.dsk_key)"
echo "key len=${#DEEPSEEK_API_KEY}"
cd ${HOME}/repo || exit 1
exec ${HOME}/miniconda3/bin/python -u ops/sft/_distill_api.py
