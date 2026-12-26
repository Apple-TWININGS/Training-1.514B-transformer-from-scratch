#!/bin/bash
# 训练看门狗：卡住就杀、自动从 latest.pt 续训。
#
# 为什么必须有：14 天的训练里，dist init 偶发挂死已经复现过两次
# （GPU 100% 占用但功耗只有 75W = NCCL 空转，日志不增长）。
# 不自动拉起的话，一次挂死就白烧一夜卡时。
#
# 判据：日志 10 分钟没增长 且 进程还在 → 认为卡住 → kill -9 → 重启
#      （正常训练每 50 步会打一行，约 1 分钟一次，10 分钟不动一定是死了）
#
# 用法：
#   setsid nohup bash ops/train/_watchdog.sh --out ${HOME}/ckpt_30b --steps 1220703 \
#       > ${HOME}/_watchdog.log 2>&1 < /dev/null &

set -u
OUT=${HOME}/ckpt_30b
STEPS=1220703
LOG=${HOME}/train_30b.log
STALL=600            # 秒：日志多久不增长算卡住
PORT=29801

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --log) LOG="$2"; shift 2 ;;
    --stall) STALL="$2"; shift 2 ;;
    *) shift ;;
  esac
done

mkdir -p "$OUT"
say() { echo "[$(date +%H:%M:%S)] $*"; }

child=""
launch() {
  say "启动训练（续训自 $OUT/latest.pt）"
  cd ${HOME}/repo || exit 1
  PYTHONPATH=${HOME}/repo NCCL_IB_DISABLE=1 NCCL_P2P_LEVEL=NVL \
    setsid ${HOME}/miniconda3/bin/python -u -m torch.distributed.run \
      --nproc_per_node=2 --master_port=$PORT ops/train/_train_1b_v2.py \
      --steps "$STEPS" --out "$OUT" >> "$LOG" 2>&1 &
  child=$!
  say "pid=$child"
}

launch
last_size=0
last_change=$(date +%s)

while true; do
  sleep 60
  if ! kill -0 "$child" 2>/dev/null; then
    say "训练进程已退出（不是卡住），看门狗结束"
    exit 0
  fi
  size=$(stat -c%s "$LOG" 2>/dev/null || echo 0)
  now=$(date +%s)
  if [ "$size" != "$last_size" ]; then
    last_size=$size
    last_change=$now
  else
    idle=$(( now - last_change ))
    if [ "$idle" -ge "$STALL" ]; then
      say "日志 ${idle}s 没增长 → 判定卡住，杀掉重启"
      pgrep -f "train_1b_v2.py --steps $STEPS" | xargs -r kill -9
      sleep 10
      launch
      last_change=$now
    fi
  fi
done
