#!/bin/bash
# 幂等启动复读监控：已在跑就直接退出；否则 setsid 拉起并写 pidfile。
# 不使用 pkill/pgrep 匹配自身命令行（那会把启动器自己杀掉）。
set -u
PIDF=${HOME}/_rep_monitor.pid
MON=${HOME}/repo/ops/eval/_rep_monitor.sh
OUT=${HOME}/_rep_monitor.out

if [ -f "$PIDF" ]; then
  OLD=$(cat "$PIDF" 2>/dev/null || echo "")
  if [ -n "$OLD" ] && kill -0 "$OLD" 2>/dev/null; then
    echo "已在运行 pid=$OLD"
    exit 0
  fi
  echo "旧 pid ($OLD) 已不在，重新启动"
fi

nohup setsid bash "$MON" < /dev/null >> "$OUT" 2>&1 &
NEW=$!
echo "$NEW" > "$PIDF"
sleep 5
if kill -0 "$NEW" 2>/dev/null; then
  echo "启动成功 pid=$NEW"
else
  echo "❌ 启动后立即退出，看 $OUT"
  exit 1
fi
echo "--- monitor log 末 2 行 ---"
tail -n 2 ${HOME}/_rep_monitor.log 2>/dev/null
echo "--- 结果目录 ---"
ls -la ${HOME}/monitor/rep/ 2>/dev/null | tail -5
echo "--- 训练 ---"
tail -n 2 ${HOME}/_train_v1416_r2.log
