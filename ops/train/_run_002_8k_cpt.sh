#!/bin/bash
# 002：8K 上下文扩展（方案 A：base100p → RoPE theta 500k + 8192 序列 CPT，120M token）
# 接在 93% 基座对照臂之后自动跑（2026-11-27 夜）
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
OUT=/root/autodl-tmp/ckpt_100p
NAME=base100p_8k
echo "== [$(date '+%F %T')] 等待 93% 基座臂完成"
for i in $(seq 1 900); do
  [ -f /root/_sft_clean-safe-mix-b93-lr2.5e-6.done ] && break
  sleep 60
done
echo "== [$(date '+%F %T')] 开始 8K CPT：init=base100p tokens=120M theta=500k seq=8192"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_ctx_extend_8k.py \
  --init "$OUT/base100p.pt" \
  --out "$OUT/${NAME}.pt" \
  --tokens 120000000 \
  --profiles longdoc_books,longdoc_ultrafine \
  --seq 8192 --bs 2 --lr 2e-5 --warmup 200 \
  --log-every 50 > /root/_ctx8k_${NAME}.log 2>&1
echo "== [$(date '+%F %T')] 8K CPT rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_needle8k.py \
  --ckpt "$OUT/${NAME}.pt" --name "$NAME" --bench both \
  --out "/root/autodl-tmp/eval/needle8k_${NAME}.json" > /root/_eval_${NAME}_needle.log 2>&1
echo "== [$(date '+%F %T')] needle8k rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py \
  --ckpt "$OUT/${NAME}.pt" --out "/root/autodl-tmp/eval/board/sft_${NAME}_610.jsonl" > /root/_eval_${NAME}_610.log 2>&1
echo "== [$(date '+%F %T')] 610 rc=$?"
touch /root/_ctx8k_done
echo "== [$(date '+%F %T')] 8K 全部完成"
