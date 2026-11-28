#!/bin/bash
# 019: legal-304 + abstain_block_v2 → 三档同题评测 + 610
set -u
cd /root/repo || exit 2
PY=/root/miniconda3-py311/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
mkdir -p "$E/board"
N=legal-abstain-b100-lr1e-6
ST=300
echo "== [$(date '+%F %T')] abstain 臂：legal-304 + abstain_block_v2（${ST} 步）"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/sft_legal-boost-b100-lr1e-6.pt" \
  --sft /root/autodl-tmp/abstain_block_v2.jsonl --out "$C/sft_${N}.pt" --steps "$ST" \
  --pack 1 --batch 8 --seq 1024 --log-every 50 --lr 1e-6 --warmup 20 > /root/_sft_${N}.log 2>&1
echo "  train rc=$?"
# 三档同题评测（同参数：temperature 0.3 / top-p 0.9 / 4-gram ban / rep 1.1 / max_new 300）
for f in rag3_none rag3_relevant rag3_irrelevant; do
  CUDA_VISIBLE_DEVICES=0 $PY -u /root/probe_own.py --ckpt "$C/sft_${N}.pt" --items /root/autodl-tmp/${f}.json \
    --max-new 300 --out "$E/${N}_${f}.json" > /root/_eval_${N}_${f}.log 2>&1
  echo "  $f rc=$?"
done
# 610
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/board/sft_${N}_610.jsonl" > /root/_eval_${N}_610.log 2>&1
echo "  610 rc=$? $(date '+%F %T')"
touch /root/_abstain_arm.done
echo "== [$(date '+%F %T')] abstain 臂完成"
