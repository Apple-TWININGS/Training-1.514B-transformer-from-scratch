#!/bin/bash
# 续训启动（不经过 _launch31b_v2.sh 的从零保护）+ 补上 93% stable watcher
set -u
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
OUT=/root/autodl-tmp/ckpt_31b_v2
PORT=29860
LOG=/root/_train_v1416_r2.log
STABLE_STEP=1173096
CONFIG=config-1_5b.yaml

export PYTHONUNBUFFERED=1
export PREFETCH_DEPTH=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRAIN_COMPILE=1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

#: 阶段配比从 config 读，绝不在脚本里抄第二份（昨晚的静默失效点）
MIX=$("$PY" -c "import json,yaml;print(json.dumps((yaml.safe_load(open('$CONFIG'))['train'].get('mix') or {}),ensure_ascii=False))") || exit 4
STAGES=$("$PY" -c "import yaml;print(str(yaml.safe_load(open('$CONFIG'))['train'].get('stages') or ''))") || exit 4
[ -z "$MIX" ] || [ "$MIX" = "{}" ] && { echo "❌ config 没有 train.mix"; exit 5; }
echo "[$(date '+%F %T')] 启动 stages=$STAGES" | tee -a "$LOG"
echo "  mix=$MIX" | tee -a "$LOG"
echo "  qa_v2 分片数 = $(ls /root/autodl-tmp/corpus-v21/qa_v2/*.bin 2>/dev/null | wc -l)" | tee -a "$LOG"
echo "  latest.pt = $(stat -c %s "$OUT/latest.pt") B" | tee -a "$LOG"

nohup /root/miniconda3/bin/torchrun --nproc_per_node=2 --master_port="$PORT" \
  ops/train/_train_1b_v2.py \
  --micro 3 --seq 4096 --out "$OUT" \
  --stages "$STAGES" --mix "$MIX" \
  --save-every 500 --log-every 50 \
  >> "$LOG" 2>&1 &
TPID=$!
echo "  torchrun pid=$TPID" | tee -a "$LOG"
echo "$TPID" > /root/_train_r2.pid

#: 93% stable watcher（原来这个没跑，本次补上）
(
  while true; do
    st=0
    if [ -s "$OUT/log.jsonl" ]; then
      st=$("$PY" -c "import json;ls=[l for l in open('$OUT/log.jsonl') if l.strip()];print(int(json.loads(ls[-1])['step']) if ls else 0)" 2>/dev/null || echo 0)
    fi
    if [ "${st:-0}" -ge "$STABLE_STEP" ] && [ ! -f "$OUT/ckpt_stable_31B_v2.pt" ]; then
      tmp="$OUT/ckpt_stable_31B_v2.pt.tmp"
      echo "[$(date '+%F %T')] watcher：step=$st ≥ $STABLE_STEP → 存 stable"
      cp "$OUT/latest.pt" "$tmp" && mv "$tmp" "$OUT/ckpt_stable_31B_v2.pt" \
        && echo "[$(date '+%F %T')] stable 已存（$(du -h "$OUT/ckpt_stable_31B_v2.pt" | cut -f1)）"
    fi
    sleep 300
  done
) >> "$LOG" 2>&1 &
WPID=$!
echo "  watcher pid=$WPID（93% → step $STABLE_STEP 自动存 stable）" | tee -a "$LOG"
echo "$WPID" > /root/_watcher_r2.pid

sleep 20
echo
echo "=== 20 秒后状态 ==="
ps -o pid=,etime=,args= -p "$TPID" | cut -c1-120
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
tail -n 12 "$LOG"
