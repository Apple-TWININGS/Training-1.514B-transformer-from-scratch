#!/bin/bash
# 002 night11：v8.3+补课『工具补课 14k』补丁 × 100% 基座
set -u
cd ${HOME}/repo || exit 2
PY=${HOME}/miniconda3/bin/python
C=${CKPT_DIR}/ckpt_100p
E=${CKPT_DIR}/eval
mkdir -p "$E/board"

echo "== [$(date '+%F %T')] 等 night10（视觉负例微调）完成"
for i in $(seq 1 1200); do [ -f ${HOME}/_night10.done ] && break; sleep 60; done

N=toolpatch-v83-b100-lr2.5e-6
ST=$(cat ${CKPT_DIR}/_toolpatch_steps.txt 2>/dev/null || echo 7952)
echo "== [$(date '+%F %T')] 工具补丁臂：chatfix 122,667 + 补课 8,151（去重后）· ${ST} 步 · lr 2.5e-6"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p.pt" \
  --sft ${CKPT_DIR}/ladder_toolpatch_v83.jsonl --out "$C/sft_${N}.pt" --steps "$ST" \
  --pack 1 --batch 8 --seq 1024 --log-every 200 --lr 2.5e-6 --warmup 100 > ${HOME}/_sft_${N}.log 2>&1
echo "  train rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/board/sft_${N}_610.jsonl" > ${HOME}/_eval_${N}_610.log 2>&1
echo "  610 rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_letter30.py --ckpt "$C/sft_${N}.pt" --name "$N" \
  --out "$E/letter30_${N}.json" > ${HOME}/_eval_${N}_letter.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_en.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/en150_${N}.json" > ${HOME}/_eval_${N}_en.log 2>&1
echo "  evals rc=$? $(date '+%F %T')"
touch ${HOME}/_toolpatch.done
touch ${HOME}/_night11.done
echo "== [$(date '+%F %T')] night11 完成"
