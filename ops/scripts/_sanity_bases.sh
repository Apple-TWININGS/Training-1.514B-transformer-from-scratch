#!/bin/bash
# 等 v8.9 训完 → 依次对 4 个 1.5B 基座跑 sanity30（20 普通 + 10 长提示）
set -u
LOG=/root/_sanity_bases.log
PY=/root/miniconda3/bin/python
D=/root/autodl-tmp/ckpt1p5
E=/root/autodl-tmp/eval

exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 等 v8.9 训练结束"
for i in $(seq 1 180); do
  [ -f /root/_v89.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] v8.9 done：$(ls /root/_v89.done 2>/dev/null || echo 未完成，仍然开始)"

for B in base80p base_latest base_75 base_60p; do
  if [ -f "$D/$B.pt" ]; then
    echo "[$(date '+%F %T')] === $B ==="
    $PY -u ops/eval/_sanity30_run.py --ckpt "$D/$B.pt" --name "$B" \
        --out "$E/sanity30_$B.json" --ntok 200 --ntok-long 380
    echo "[$(date '+%F %T')] $B rc=$?"
  fi
done
touch /root/_sanity_bases.done
echo "[$(date '+%F %T')] 全部完成"
