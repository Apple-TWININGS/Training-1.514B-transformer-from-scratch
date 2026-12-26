#!/bin/bash
# 002 夜间第二轮：安全补课臂 → 8K-SFT（2026-11-28 凌晨）
set -u
cd ${HOME}/repo || exit 2
PY=${HOME}/miniconda3/bin/python
C=${CKPT_DIR}/ckpt_100p
E=${CKPT_DIR}/eval
N1=safety-boost-b100-lr1e-6
echo "== [$(date '+%F %T')] 安全补课臂（5966 条，187 步，lr 1e-6）"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/sft_legal-boost-b100-lr1e-6.pt" \
  --sft ${CKPT_DIR}/ladder_safety_boost.jsonl --out "$C/sft_${N1}.pt" --steps 187 --pack 1 --batch 8 --seq 1024 \
  --log-every 30 --lr 1e-6 --warmup 30 > ${HOME}/_sft_${N1}.log 2>&1
echo "train rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N1}.pt" --out "$E/board/sft_${N1}_610.jsonl" > ${HOME}/_eval_${N1}_610.log 2>&1
echo "610 rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_letter30.py --ckpt "$C/sft_${N1}.pt" --name "$N1" --out "$E/letter30_${N1}.json" > ${HOME}/_eval_${N1}_letter.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_en.py --ckpt "$C/sft_${N1}.pt" --out "$E/en150_${N1}.json" > ${HOME}/_eval_${N1}_en.log 2>&1
echo "safety evals rc=$? $(date '+%F %T')"
touch ${HOME}/_safety_boost.done

N2=clean-safe-mix-b8k-lr2.5e-6
echo "== [$(date '+%F %T')] 8K-SFT：base100p_8k + chatfix 数据（7697 步）"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p_8k.pt" \
  --sft ${CKPT_DIR}/ladder_chatfix_b100.jsonl --out "$C/sft_${N2}.pt" --steps 7697 --pack 1 --batch 8 --seq 1024 \
  --log-every 200 --lr 2.5e-6 --warmup 100 > ${HOME}/_sft_8ksft.log 2>&1
echo "8k-sft train rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N2}.pt" --out "$E/board/sft_${N2}_610.jsonl" > ${HOME}/_eval_${N2}_610.log 2>&1
echo "8k-sft 610 rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_needle8k.py --ckpt "$C/sft_${N2}.pt" --name "$N2" --bench both --out "$E/needle8k_${N2}.json" > ${HOME}/_eval_${N2}_needle.log 2>&1
echo "8k-sft needle rc=$?"
touch ${HOME}/_8ksft.done
echo "== [$(date '+%F %T')] 第二轮全部完成"
