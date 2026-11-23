#!/bin/bash
set -u
export DEEPSEEK_API_KEY="$(cat /root/.dsk_key)"
echo "key len=${#DEEPSEEK_API_KEY}"
cd /root/repo || exit 1
exec /root/miniconda3/bin/python -u ops/sft/_distill_api.py
