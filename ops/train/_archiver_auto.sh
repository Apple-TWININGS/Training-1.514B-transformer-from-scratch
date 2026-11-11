#!/bin/bash
# 25% / 50% / 62% / 75% / 87% 归档自动触发器（93% 已由 _watcher.py 负责）
# 每 300 秒调一次 _archiver_once.py；它自己是幂等的（目标文件在就跳过）。
# 只在「归档目录文件数发生变化」时才写日志，避免日志被"无事发生"刷满。
set -u
PY=/root/miniconda3/bin/python
ARC=/root/autodl-tmp/ckpt_31b_v2/archive
LOG=/root/_archiver_auto.log
HB=/root/_archiver_auto.heartbeat
PIDF=/root/_archiver_auto.pid

mkdir -p "$ARC"
echo $$ > "$PIDF"
n_prev=$(ls -1 "$ARC" 2>/dev/null | wc -l)
echo "[$(date '+%F %T')] 自动归档启动 · 已有 $n_prev 个存档" >> "$LOG"

while true; do
  step=0
  if [ -s /root/autodl-tmp/ckpt_31b_v2/log.jsonl ]; then
    step=$(tail -n 1 /root/autodl-tmp/ckpt_31b_v2/log.jsonl 2>/dev/null \
           | "$PY" -c 'import json,sys
try: print(int(json.loads(sys.stdin.read())["step"]))
except Exception: print(0)' 2>/dev/null || echo 0)
  fi
  echo "$(date '+%F %T') step=$step archives=$n_prev" > "$HB"
  out=$("$PY" /root/_archiver_once.py 2>&1)
  n_now=$(ls -1 "$ARC" 2>/dev/null | wc -l)
  if [ "$n_now" != "$n_prev" ]; then
    {
      echo "===== [$(date '+%F %T')] 归档 $n_prev -> $n_now ====="
      echo "$out"
      ls -lh "$ARC" | tail -3
    } >> "$LOG"
    #: 2026-11-11：归档点顺带算一次验证 loss（便宜的过拟合信号）。
    #: 用逐行 bf16 前向，约 5 秒；结果追加到 /root/monitor/val/val_trend.csv
    "$PY" /root/repo/ops/eval/val_loss.py --tag "archive_${n_now}" \
      --ckpt /root/autodl-tmp/ckpt_31b_v2/latest.pt >> /root/_val_loss.log 2>&1 || true
    n_prev=$n_now
  fi
  sleep 300
done
