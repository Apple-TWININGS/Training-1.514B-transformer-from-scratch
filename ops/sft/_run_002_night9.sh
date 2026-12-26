#!/bin/bash
# 002 night9：综合平衡臂（加权采样，单模型）→ 610 + GSM8K-CN + letter/en
set -u
cd ${HOME}/repo || exit 2
PY=${HOME}/miniconda3/bin/python
C=${CKPT_DIR}/ckpt_100p
E=${CKPT_DIR}/eval
mkdir -p "$E/board"

echo "== [$(date '+%F %T')] 等 night8 完成"
for i in $(seq 1 1200); do [ -f ${HOME}/_night8.done ] && break; sleep 60; done

N=balanced-v1-b100-lr2.5e-6
ST=$(cat ${CKPT_DIR}/_balanced_steps.txt 2>/dev/null || echo 11000)
MIX='{"tool*":2.5,"safety*":2.5,"crisis":2.5,"honest*":2.0,"identity*":2.0,"legal*":1.2,"law*":1.2,"contract*":1.2,"cot*":1.2,"gsm8k*":1.2,"empathy*":1.5,"chat_multi*":1.2,"fmt*":2.0,"code*":0.8,"knowledge":0.9,"know":0.9,"default":1.0}'
echo "== [$(date '+%F %T')] 平衡臂：${ST} 步 · lr 2.5e-6 · mix=$MIX"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p.pt" \
  --sft ${CKPT_DIR}/ladder_balanced_v1.jsonl --out "$C/sft_${N}.pt" --steps "$ST" \
  --pack 1 --batch 8 --seq 1024 --log-every 200 --lr 2.5e-6 --warmup 100 --mix "$MIX" \
  > ${HOME}/_sft_${N}.log 2>&1
echo "  train rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/board/sft_${N}_610.jsonl" > ${HOME}/_eval_${N}_610.log 2>&1
echo "  610 rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_gsm8k_cn.py --ckpt "$C/sft_${N}.pt" --name "$N" \
  --data ${CKPT_DIR}/gsm8k_cn_eval.jsonl --out "$E/gsm8k_cn_${N}.json" > ${HOME}/_eval_${N}_gsm.log 2>&1
echo "  gsm8k rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_letter30.py --ckpt "$C/sft_${N}.pt" --name "$N" \
  --out "$E/letter30_${N}.json" > ${HOME}/_eval_${N}_letter.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_en.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/en150_${N}.json" > ${HOME}/_eval_${N}_en.log 2>&1
echo "  evals rc=$? $(date '+%F %T')"
# 基线：安全 305 臂的 GSM8K-CN 分数（对照用）
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_gsm8k_cn.py --ckpt "$C/sft_safety-boost-b100-lr1e-6.pt" \
  --name safety-305 --data ${CKPT_DIR}/gsm8k_cn_eval.jsonl --out "$E/gsm8k_cn_safety305.json" \
  > ${HOME}/_eval_gsm8k_safety305.log 2>&1
echo "  gsm8k-baseline rc=$?"
touch ${HOME}/_balanced.done
touch ${HOME}/_night9.done
echo "== [$(date '+%F %T')] night9 完成"
