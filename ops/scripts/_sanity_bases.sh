#!/bin/bash
# 等 v8.9 训完 → 依次对 4 个 1.5B 基座跑 sanity30（20 普通 + 10 长提示）
set -u
LOG=${HOME}/_sanity_bases.log
PY=${HOME}/miniconda3/bin/python
D=${CKPT_DIR}/ckpt1p5
E=${CKPT_DIR}/eval

exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 等 v8.9 训练结束"
for i in $(seq 1 180); do
  [ -f ${HOME}/_v89.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] v8.9 done：$(ls ${HOME}/_v89.done 2>/dev/null || echo 未完成，仍然开始)"

for B in base80p base_latest base_75 base_60p; do
  if [ -f "$D/$B.pt" ]; then
    echo "[$(date '+%F %T')] === $B ==="
    $PY -u ops/eval/_sanity30_run.py --ckpt "$D/$B.pt" --name "$B" \
        --out "$E/sanity30_$B.json" --ntok 200 --ntok-long 380
    echo "[$(date '+%F %T')] $B rc=$?"
  fi
done
touch ${HOME}/_sanity_bases.done
echo "[$(date '+%F %T')] 全部完成"
