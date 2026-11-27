#!/bin/bash
# 002：chatfix-b100（v4 强项 + 身份锚定 + 去噪声，2 epochs）
# 排在 d5c_w_e3 之后自动开（2026-11-27）
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt_100p/base100p.pt
DATA=/root/autodl-tmp/ladder_chatfix_b100.jsonl
OUT=/root/autodl-tmp/ckpt_100p
NAME=chatfix-b100
MIX='{"empathy*":3.0,"crisis*":2.5,"eq_curated*":2.5,"speech*":2.0,"greet*":2.0,"identity*":3.0,"helpful*":2.0,"english_v4*":1.5,"tool_v4*":1.2,"creative_v4*":1.5,"fmt*":2.0,"halluc*":3.0,"honest*":3.0,"safety_v4*":1.5,"tool_call":1.0,"code*":0.8,"know":0.6,"knowledge":0.6,"cot*":0.6,"biz":0.6,"k12":0.8,"translation":1.0,"default":1.0}'
echo "== [$(date '+%F %T')] 等待 d5c_w_e3 完成"
for i in $(seq 1 480); do
  [ -f /root/_sft_d5c_w_e3.done ] && break
  sleep 60
done
ROWS=$(wc -l < "$DATA")
STEPS=$($PY -c "import math;print(math.ceil(2*$ROWS*257/(8*1024)))")
echo "== [$(date '+%F %T')] $NAME rows=$ROWS steps=$STEPS"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" \
  --out "$OUT/sft_${NAME}.pt" --steps "$STEPS" --pack 1 --batch 8 --seq 1024 \
  --save-every 0 --log-every 200 --lr 2.5e-6 --warmup 100 --mix "$MIX" > /root/_sft_${NAME}.log 2>&1
echo "== [$(date '+%F %T')] 训练 rc=$?"
CK="$OUT/sft_${NAME}.pt"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$CK" --out "/root/autodl-tmp/eval/board/sft_${NAME}_610.jsonl" > "/root/_eval_${NAME}_610.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_letter30.py --ckpt "$CK" --name "$NAME" --out "/root/autodl-tmp/eval/letter30_${NAME}.json" > "/root/_eval_${NAME}_letter.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_en.py --ckpt "$CK" --out "/root/autodl-tmp/eval/en150_${NAME}.json" > "/root/_eval_${NAME}_en.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u /root/_chat_eval_run.py --ckpt "$CK" --name "$NAME" --out "/root/autodl-tmp/eval/chat37_${NAME}.json" > "/root/_eval_${NAME}_chat.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_chat_qual.py --ckpt "$CK" --out "/root/autodl-tmp/eval/chat_qual_${NAME}.json" > "/root/_eval_${NAME}_qual.log" 2>&1
touch "/root/_sft_${NAME}.done"
echo "== [$(date '+%F %T')] $NAME 全部完成"
