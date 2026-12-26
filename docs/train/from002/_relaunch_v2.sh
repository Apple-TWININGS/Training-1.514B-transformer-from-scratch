#!/bin/bash
# 统一重启入口：混料从 ops/train/_mix_v2.json 读，不再把 JSON 手抄进命令行
# （手抄过一次，转义把 \n 吃掉导致 json.loads 失败）
#
# 用法： bash ops/train/_relaunch_v2.sh [日志后缀]
set -eu
cd ${HOME}/repo || exit 1

MIXFILE=${MIXFILE:-${HOME}/repo/ops/train/_mix_v2.json}
LOG=${HOME}/_train_v1416_${1:-r13}.log
OUT=${CKPT_DIR}/ckpt_31b_v2

[ -f "$MIXFILE" ] || { echo "✗ 没有 $MIXFILE"; exit 2; }
#: 先校验 JSON（含 _comment 字段也能过），再压成一行传给 --mix
MIX=$(${HOME}/miniconda3/bin/python - "$MIXFILE" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
m.pop("_comment", None)
print(json.dumps(m, ensure_ascii=False, separators=(",", ":")))
PY
)
echo "混料: $MIX"

pkill -f 'torchrun.*_train_1b_v2' 2>/dev/null || true
sleep 6
pkill -KILL -f '_train_1b_v2.py' 2>/dev/null || true
sleep 3

export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 SAMPLER_FF=1 TRAIN_COMPILE=1
nohup ${HOME}/miniconda3/bin/python -u ${HOME}/miniconda3/bin/torchrun \
  --nproc_per_node=2 --master_port=29860 ops/train/_train_1b_v2.py \
  --micro 3 --seq 4096 --out "$OUT" \
  --stages 0.75,0.93 --mix "$MIX" --save-every 500 --log-every 50 \
  >> "$LOG" 2>&1 &
echo "launched pid=$! → $LOG"

sleep 90
echo "进程: $(pgrep -c -f '[o]ps/train/_train_1b_v2.py')"
grep -E '没有可用分片|快进|进入 (base|mid|decay)' "$LOG" | tail -3
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
