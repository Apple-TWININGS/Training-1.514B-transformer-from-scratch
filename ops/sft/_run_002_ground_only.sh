#!/bin/bash
# 002: 只 grounding 的对照臂（base100p + grounding_sft_v2，560 步同算力）
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
N=ground-only-b100-lr1e-6
mkdir -p "$E/board"
echo "== [$(date '+%F %T')] 对照臂：grounding-only 560 步"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p.pt" \
  --sft /root/autodl-tmp/grounding_sft_v2.jsonl --out "$C/sft_${N}.pt" --steps 560 \
  --pack 1 --batch 8 --seq 1024 --log-every 20 --lr 1e-6 --warmup 20 > /root/_sft_${N}.log 2>&1
echo "  train rc=$?"
for f in rag3_none rag3_relevant rag3_irrelevant; do
  CUDA_VISIBLE_DEVICES=0 $PY -u /root/probe_own.py --ckpt "$C/sft_${N}.pt" --items /root/autodl-tmp/${f}.json \
    --max-new 300 --out "$E/${N}_${f}.json" > /root/_eval_${N}_${f}.log 2>&1
  echo "  $f rc=$?"
done
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/board/sft_${N}_610.jsonl" > /root/_eval_${N}_610.log 2>&1
echo "  610 rc=$? $(date '+%F %T')"
touch /root/_ground_only.done
echo "== 对照臂完成"
