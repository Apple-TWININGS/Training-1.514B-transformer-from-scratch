#!/bin/bash
# 2026-11-21 重启入口 v3：显式写全参数（旧 _relaunch_v2.sh 漏了 --lr/--accum/--tokens，
# 直接用它会把 lr 变回默认 3e-4，务必用本脚本）
set -eu
cd ${HOME}/repo || exit 1

MIXFILE=${HOME}/repo/ops/train/_mix_v3.json
LOG=${HOME}/_train_v1416_r14.log
OUT=${CKPT_DIR}/ckpt_31b_v2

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
  --micro 3 --seq 4096 --accum 8 --tokens 36000000000 \
  --out "$OUT" --stages 0.75,0.93 --lr 1.6e-4 \
  --mix "$MIX" --save-every 500 --log-every 20 \
  >> "$LOG" 2>&1 &
echo "launched pid=$! → $LOG"

sleep 90
echo "进程: $(pgrep -c -f '[o]ps/train/_train_1b_v2.py')"
grep -E '进入 (base|mid|decay)|配比乘数' "$LOG" | tail -2
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
