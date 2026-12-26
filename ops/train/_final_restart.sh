#!/bin/bash
# 最终重启：停机 → 闸门复检 → 启动（含采样器快进）
set -u
PY=${HOME}/miniconda3/bin/python
CK=${CKPT_DIR}/ckpt_31b_v2
LOG=${HOME}/_final_restart.log
exec > >(tee -a "$LOG") 2>&1
echo "########## 最终重启 $(date '+%F %T') ##########"

echo
echo "=== 1. 停机 ==="
#: 先杀旧 watcher，避免本次启动后有两个 watcher 抢 stable
if [ -f ${HOME}/_watcher_r2.pid ]; then
  OW=$(cat ${HOME}/_watcher_r2.pid)
  kill "$OW" 2>/dev/null && echo "  已停旧 watcher pid=$OW" || echo "  旧 watcher 已不在"
fi
PID=$(ps aux | grep -m1 'python.*_train_1b_v2' | awk '{print $2}')
echo "  训练 PID=$PID"
tail -1 "$CK/log.jsonl" | sed 's/^/  停机前末条日志：/'
kill -TERM "$PID" 2>/dev/null
for i in $(seq 1 20); do sleep 2; ps -p "$PID" >/dev/null 2>&1 || { echo "  已退出（${i}0s）"; break; }; done
pkill -f 'ops/train/_train_1b_v2.py' 2>/dev/null
sleep 5
echo "  剩余进程 = $(ps -eo args | grep -c '[_]train_1b_v2' || true)"

echo
echo "=== 2. 等显存释放 ==="
for i in $(seq 1 40); do
  U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | tr '\n' ' ' | sed 's/ *$//')
  [ "$U" = "0 0" ] && { echo "  ✅ 0/0 MiB（第 ${i} 次）"; break; }
  sleep 3
done

echo
echo "=== 3. 闸门复检（--after-stop） ==="
cd ${HOME}/repo || exit 11
"$PY" ${HOME}/_preflight_gate.py --after-stop > ${HOME}/_gate_final.txt 2>&1
GRC=$?
tail -n 26 ${HOME}/_gate_final.txt
if [ "$GRC" -eq 1 ]; then
  echo "########## ❌ 闸门 FAIL，**不启动**，先修 ##########"
  exit 20
fi
echo "  闸门退出码=$GRC（0 全绿 / 2 仅 WARN）"

echo
echo "=== 4. 启动（SAMPLER_FF=1 快进到 step0） ==="
bash ${HOME}/_relaunch.sh

echo
echo "=== 5. 等 100 秒看首次日志 ==="
sleep 100
date '+%H:%M:%S'
grep -E '续训|采样器快进|不重放|进入 .* 阶段|watcher' ${HOME}/_train_v1416_r2.log | tail -6
tail -n 4 ${HOME}/_train_v1416_r2.log
echo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
echo "########## 完成 $(date '+%F %T') ##########"
