#!/bin/bash
# 021：V11-v2 配方（88,557 行基线）+ 补弱项 19,585 行 = 108,142 行，2 epochs，lr 2.5e-6（2026-11-26）
# 单卡 A800，不加对照臂。
set -u
cd ${HOME}/repo || exit 2
PY=${HOME}/miniconda3/bin/python
BASE=${CKPT_DIR}/ckpt_100p/base100p.pt
DATA=${CKPT_DIR}/sft/V11-v2-plus-weak-20261126.jsonl
OUT=${CKPT_DIR}/ckpt_021
mkdir -p "$OUT" ${CKPT_DIR}/eval/board
ROWS=$(wc -l < "$DATA")
STEPS=$($PY -c "import math;print(math.ceil(2*$ROWS*257/(8*1024)))")
echo "== [$(date '+%F %T')] V11-v2+补弱项 rows=$ROWS steps=$STEPS"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" \
  --out "$OUT/sft_v11v2plus_weak.pt" --steps "$STEPS" --pack 1 --batch 8 --seq 1024 \
  --save-every 0 --log-every 200 --lr 2.5e-6 --warmup 100 > ${HOME}/_sft_v11v2plus.log 2>&1
echo "== [$(date '+%F %T')] 训练 rc=$?"
CK="$OUT/sft_v11v2plus_weak.pt"
CUDA_VISIBLE_DEVICES=0 $PY ops/eval/_board610_run.py --ckpt "$CK" --out ${CKPT_DIR}/eval/board/sft_v11v2plus_610.jsonl > ${HOME}/_eval_v11v2plus_610.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY ops/eval/_eval_letter30.py --ckpt "$CK" --name v11v2plus_weak --out ${CKPT_DIR}/eval/letter30_v11v2plus_weak.json > ${HOME}/_eval_v11v2plus_letter.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY ops/eval/_eval_en.py --ckpt "$CK" --out ${CKPT_DIR}/eval/en150_v11v2plus_weak.json > ${HOME}/_eval_v11v2plus_en.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY ${HOME}/_chat_eval_run.py --ckpt "$CK" --name v11v2plus_weak --out ${CKPT_DIR}/eval/chat37_v11v2plus_weak.json > ${HOME}/_eval_v11v2plus_chat.log 2>&1
touch ${HOME}/_v11v2plus.done
echo "== [$(date '+%F %T')] 全部完成"
