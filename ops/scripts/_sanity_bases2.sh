#!/bin/bash
# 修好路径后重跑 4 个基座的 sanity30（v8.9 已完成，不用再等）
# 原脚本的错：没 cd 到仓库根，用了相对路径 ops/eval/... → "can't open file"
set -u
cd ${HOME}/repo || exit 1
LOG=${HOME}/_sanity_bases2.log
PY=${HOME}/miniconda3/bin/python
D=${CKPT_DIR}/ckpt1p5
E=${CKPT_DIR}/eval
exec >> "$LOG" 2>&1
mkdir -p "$E"
echo "[$(date '+%F %T')] 开始（v8.9 已完成）cwd=$(pwd)"
for B in base80p base_latest base_75 base_60p; do
  if [ ! -f "$D/$B.pt" ]; then echo "[$(date '+%F %T')] $B 缺文件，跳过"; continue; fi
  echo "[$(date '+%F %T')] === $B ==="
  $PY -u ops/eval/_sanity30_run.py --ckpt "$D/$B.pt" --name "$B" \
      --out "$E/sanity30_$B.json" --ntok 200 --ntok-long 380
  echo "[$(date '+%F %T')] $B rc=$?"
done
touch ${HOME}/_sanity_bases2.done
echo "[$(date '+%F %T')] 全部完成"
