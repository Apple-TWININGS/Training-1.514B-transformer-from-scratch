#!/bin/bash
# 每小时健康快照（常驻）。_health_check.py 只写文件，这里不负责告警推送。
set -u
PY=/root/miniconda3/bin/python
S=/root/repo/ops/train/_health_check.py
PIDF=/root/_health.pid
echo $$ > "$PIDF"
echo "[$(date '+%F %T')] 健康检查启动 pid=$$" >> /root/_health.log
while true; do
  "$PY" "$S" >> /root/_health.out 2>&1
  sleep 3600
done
