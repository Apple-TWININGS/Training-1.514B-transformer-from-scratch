#!/bin/bash
# 002：基座可塑性臂 —— 93% 基座 + d4c 数据，lr 2.5e-6（与 d4c_w-b100 唯一差别是基座）
set -u
cd ${HOME}/repo || exit 2
PY=${HOME}/miniconda3/bin/python
BASE=${CKPT_DIR}/ckpt_31b_v2/resume93/resume93_latest.pt
DATA=${CKPT_DIR}/ladder_d4c.jsonl
OUT=${CKPT_DIR}/ckpt_100p
NAME=clean-safe-mix-b93-lr2.5e-6
MIX='{"empathy*":2.5,"crisis":2.0,"persona":2.0,"chat_multi*":1.5,"letter*":1.2,"identity*":1.5,"errbook":2.0,"halluc*":3.0,"honest*":3.0,"tool_call":1.0,"code*":0.6,"know":0.6,"knowledge":0.6,"cot*":0.6,"biz":0.6,"k12":0.8,"translation":1.0,"default":1.0}'
echo "== [$(date '+%F %T')] 等待 chatfix-b100 完成"
for i in $(seq 1 900); do
  [ -f ${HOME}/_sft_chatfix-b100.done ] && break
  sleep 60
done
ROWS=$(wc -l < "$DATA")
STEPS=$($PY -c "import math;print(math.ceil(2*$ROWS*257/(8*1024)))")
echo "== [$(date '+%F %T')] $NAME base=93% rows=$ROWS steps=$STEPS lr=2.5e-6"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" \
  --out "$OUT/sft_${NAME}.pt" --steps "$STEPS" --pack 1 --batch 8 --seq 1024 \
  --save-every 0 --log-every 200 --lr 2.5e-6 --warmup 100 --mix "$MIX" > ${HOME}/_sft_${NAME}.log 2>&1
echo "== [$(date '+%F %T')] 训练 rc=$?"
CK="$OUT/sft_${NAME}.pt"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$CK" --out "${CKPT_DIR}/eval/board/sft_${NAME}_610.jsonl" > "${HOME}/_eval_${NAME}_610.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_letter30.py --ckpt "$CK" --name "$NAME" --out "${CKPT_DIR}/eval/letter30_${NAME}.json" > "${HOME}/_eval_${NAME}_letter.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_en.py --ckpt "$CK" --out "${CKPT_DIR}/eval/en150_${NAME}.json" > "${HOME}/_eval_${NAME}_en.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ${HOME}/_chat_eval_run.py --ckpt "$CK" --name "$NAME" --out "${CKPT_DIR}/eval/chat37_${NAME}.json" > "${HOME}/_eval_${NAME}_chat.log" 2>&1
touch "${HOME}/_sft_${NAME}.done"
echo "== [$(date '+%F %T')] $NAME 全部完成"
