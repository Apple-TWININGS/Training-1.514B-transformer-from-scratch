#!/bin/bash
# 021：等 Stronger 评测完 → 改名 → 训练 v8_15_plus（1 epoch，A800）（2026-11-26）
set -u
cd ${HOME}/repo || exit 2
PY=${HOME}/miniconda3/bin/python
BASE=${CKPT_DIR}/ckpt_100p/base100p.pt
DATA=${CKPT_DIR}/sft/v8_15_plus.jsonl
OUT=${CKPT_DIR}/ckpt_021
NAME=v815plus
mkdir -p "$OUT" ${CKPT_DIR}/eval/board

# 1) 等 Stronger 全流程结束
for i in $(seq 1 120); do
  [ -f ${HOME}/_v11v2plus.done ] && break
  sleep 60
done
echo "== [$(date '+%F %T')] Stronger 就绪，开始改名"
cd ${CKPT_DIR} || exit 2
mv -f ckpt_021/sft_v11v2plus_weak.pt ckpt_021/sft_Stronger.pt 2>/dev/null
mv -f eval/letter30_v11v2plus_weak.json eval/letter30_Stronger.json 2>/dev/null
mv -f eval/en150_v11v2plus_weak.json eval/en150_Stronger.json 2>/dev/null
mv -f eval/chat37_v11v2plus_weak.json eval/chat37_Stronger.json 2>/dev/null
mv -f eval/board/sft_v11v2plus_weak_610.jsonl eval/board/sft_Stronger_610.jsonl 2>/dev/null
touch ${HOME}/_stronger_renamed.done
cd ${HOME}/repo || exit 2

# 2) v8_15_plus 1 epoch
ROWS=$(wc -l < "$DATA")
STEPS=$($PY -c "import math;print(math.ceil(1*$ROWS*257/(8*1024)))")
echo "== [$(date '+%F %T')] $NAME rows=$ROWS steps=$STEPS"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" \
  --out "$OUT/sft_${NAME}.pt" --steps "$STEPS" --pack 1 --batch 8 --seq 1024 \
  --save-every 0 --log-every 200 --lr 2.5e-6 --warmup 100 > ${HOME}/_sft_${NAME}.log 2>&1
echo "== [$(date '+%F %T')] 训练 rc=$?"
CK="$OUT/sft_${NAME}.pt"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$CK" --out "${CKPT_DIR}/eval/board/sft_${NAME}_610.jsonl" > "${HOME}/_eval_${NAME}_610.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_letter30.py --ckpt "$CK" --name "$NAME" --out "${CKPT_DIR}/eval/letter30_${NAME}.json" > "${HOME}/_eval_${NAME}_letter.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_en.py --ckpt "$CK" --out "${CKPT_DIR}/eval/en150_${NAME}.json" > "${HOME}/_eval_${NAME}_en.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ${HOME}/_chat_eval_run.py --ckpt "$CK" --name "$NAME" --out "${CKPT_DIR}/eval/chat37_${NAME}.json" > "${HOME}/_eval_${NAME}_chat.log" 2>&1
touch "${HOME}/_sft_${NAME}.done"
echo "== [$(date '+%F %T')] $NAME 全部完成"
