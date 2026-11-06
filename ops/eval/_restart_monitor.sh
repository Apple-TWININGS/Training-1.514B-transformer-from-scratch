#!/bin/bash
# 重启复读监控（按 pidfile，不用 pkill，避免自匹配）
set -u
if [ -f /root/_rep_monitor.pid ]; then
  OLD=$(cat /root/_rep_monitor.pid 2>/dev/null || echo "")
  if [ -n "${OLD:-}" ] && kill -0 "$OLD" 2>/dev/null; then
    kill "$OLD" 2>/dev/null && echo "已停旧监控 pid=$OLD"
    sleep 2
  fi
fi
bash /root/_start_monitor.sh
echo "--- heartbeat ---"
cat /root/monitor/rep/.heartbeat 2>/dev/null || echo "(暂无，等一轮)"
