#!/bin/bash
# 002：v8_16 + v10 + 补强 的「去噪+补 EQ」v4 版，排在 d5c_w_e3 之后（2026-11-26）
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt_100p/base100p.pt
DATA=/root/autodl-tmp/sft021/v8_16_v10_plus_v4.jsonl
OUT=/root/autodl-tmp/ckpt_100p
NAME=v816v10plus_v4
echo "== [$(date '+%F %T')] 等待 d5c_w_e3 完成"
for i in $(seq 1 480); do
  [ -f /root/_sft_d5c_w_e3.done ] && break
  sleep 60
done
echo "== [$(date '+%F %T')] d5c_w_e3 已结束，开始 $NAME"
ROWS=$(wc -l < "$DATA")
STEPS=$($PY -c "import math;print(math.ceil(1*$ROWS*257/(8*1024)))")
echo "== [$(date '+%F %T')] $NAME rows=$ROWS steps=$STEPS"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" \
  --out "$OUT/sft_${NAME}.pt" --steps "$STEPS" --pack 1 --batch 8 --seq 1024 \
  --save-every 0 --log-every 200 --lr 2.5e-6 --warmup 100 > /root/_sft_${NAME}.log 2>&1
echo "== [$(date '+%F %T')] 训练 rc=$?"
CK="$OUT/sft_${NAME}.pt"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$CK" --out "/root/autodl-tmp/eval/board/sft_${NAME}_610.jsonl" > "/root/_eval_${NAME}_610.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_letter30.py --ckpt "$CK" --name "$NAME" --out "/root/autodl-tmp/eval/letter30_${NAME}.json" > "/root/_eval_${NAME}_letter.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_en.py --ckpt "$CK" --out "/root/autodl-tmp/eval/en150_${NAME}.json" > "/root/_eval_${NAME}_en.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u /root/_chat_eval_run.py --ckpt "$CK" --name "$NAME" --out "/root/autodl-tmp/eval/chat37_${NAME}.json" > "/root/_eval_${NAME}_chat.log" 2>&1
touch "/root/_sft_${NAME}.done"
echo "== [$(date '+%F %T')] $NAME 全部完成"
