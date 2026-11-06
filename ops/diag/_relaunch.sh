#!/bin/bash
# 续训启动（干净版：无 BOM、UTF-8；不经过 _launch31b_v2.sh 的从零保护）
# 采样器快进由训练器按 SAMPLER_FF 自动完成；93% watcher 单独进程（_watcher.py）
set -u
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
OUT=/root/autodl-tmp/ckpt_31b_v2
PORT=29860
LOG=/root/_train_v1416_r2.log
CONFIG=config-1_5b.yaml

export PYTHONUNBUFFERED=1
export PREFETCH_DEPTH=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRAIN_COMPILE=1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export SAMPLER_FF=1

#: 阶段配比从 config 读，不在脚本里抄第二份（v14.16 之前的静默失效点）
MIX=$("$PY" -c "import json,yaml;print(json.dumps((yaml.safe_load(open('$CONFIG'))['train'].get('mix') or {}),ensure_ascii=False))") || exit 4
STAGES=$("$PY" -c "import yaml;print(str(yaml.safe_load(open('$CONFIG'))['train'].get('stages') or ''))") || exit 4
if [ -z "$MIX" ] || [ "$MIX" = "{}" ]; then
  echo "❌ config 没有 train.mix"; exit 5
fi
echo "[$(date '+%F %T')] 启动 stages=$STAGES" | tee -a "$LOG"
echo "  mix=$MIX" | tee -a "$LOG"
echo "  qa_v2 分片数 = $(ls /root/autodl-tmp/corpus-v21/qa_v2/*.bin 2>/dev/null | wc -l)" | tee -a "$LOG"
echo "  latest.pt = $(stat -c %s "$OUT/latest.pt") B" | tee -a "$LOG"
echo "  SAMPLER_FF=$SAMPLER_FF（续训空转 step0 步，不重放）" | tee -a "$LOG"

nohup /root/miniconda3/bin/torchrun --nproc_per_node=2 --master_port="$PORT" \
  ops/train/_train_1b_v2.py \
  --micro 3 --seq 4096 --out "$OUT" \
  --stages "$STAGES" --mix "$MIX" \
  --save-every 500 --log-every 50 \
  >> "$LOG" 2>&1 &
TPID=$!
echo "  torchrun pid=$TPID" | tee -a "$LOG"
echo "$TPID" > /root/_train_r2.pid

#: 93% stable watcher（独立进程）
pkill -f '/root/_watcher.py' 2>/dev/null
nohup "$PY" -u /root/_watcher.py > /root/_watcher_r3.log 2>&1 &
WPID=$!
echo "$WPID" > /root/_watcher_r3.pid
echo "  watcher pid=$WPID（93% → step 1,173,096 自动存 stable）" | tee -a "$LOG"

sleep 15
echo
echo "=== 15 秒后 ==="
ps -o pid=,etime= -p "$TPID"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
tail -n 6 "$LOG"
