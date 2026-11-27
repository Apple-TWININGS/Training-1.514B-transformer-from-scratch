#!/bin/bash
# 021：lr 检查臂 —— 100% 基座 + d4c 数据，lr 5e-6（2×，其余与 d4c_w 完全一致）
# 回答“更强基座是否推不动、lr 给高能否补回来”
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt_100p/base100p.pt
DATA=/root/autodl-tmp/ladder_d4c.jsonl
OUT=/root/autodl-tmp/ckpt_021
NAME=clean-safe-mix-b100-lr5e-6
MIX='{"empathy*":2.5,"crisis":2.0,"persona":2.0,"chat_multi*":1.5,"letter*":1.2,"identity*":1.5,"errbook":2.0,"halluc*":3.0,"honest*":3.0,"tool_call":1.0,"code*":0.6,"know":0.6,"knowledge":0.6,"cot*":0.6,"biz":0.6,"k12":0.8,"translation":1.0,"default":1.0}'
echo "== [$(date '+%F %T')] 等待 d5c_eq2 完成"
for i in $(seq 1 600); do
  [ -f /root/_sft_d5c_eq2.done ] && break
  sleep 60
done
mkdir -p "$OUT" /root/autodl-tmp/eval/board
ROWS=$(wc -l < "$DATA")
STEPS=$($PY -c "import math;print(math.ceil(2*$ROWS*257/(8*1024)))")
echo "== [$(date '+%F %T')] $NAME rows=$ROWS steps=$STEPS lr=5e-6"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" \
  --out "$OUT/sft_${NAME}.pt" --steps "$STEPS" --pack 1 --batch 8 --seq 1024 \
  --save-every 0 --log-every 200 --lr 5e-6 --warmup 100 --mix "$MIX" > /root/_sft_${NAME}.log 2>&1
echo "== [$(date '+%F %T')] 训练 rc=$?"
CK="$OUT/sft_${NAME}.pt"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$CK" --out "/root/autodl-tmp/eval/board/sft_${NAME}_610.jsonl" > "/root/_eval_${NAME}_610.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_letter30.py --ckpt "$CK" --name "$NAME" --out "/root/autodl-tmp/eval/letter30_${NAME}.json" > "/root/_eval_${NAME}_letter.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_en.py --ckpt "$CK" --out "/root/autodl-tmp/eval/en150_${NAME}.json" > "/root/_eval_${NAME}_en.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u /root/_chat_eval_run.py --ckpt "$CK" --name "$NAME" --out "/root/autodl-tmp/eval/chat37_${NAME}.json" > "/root/_eval_${NAME}_chat.log" 2>&1
touch "/root/_sft_${NAME}.done"
echo "== [$(date '+%F %T')] $NAME 全部完成"
