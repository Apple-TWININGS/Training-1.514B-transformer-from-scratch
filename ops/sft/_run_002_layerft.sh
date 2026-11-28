#!/bin/bash
# 002: B 方案 —— 只训最后 4 层（ln_f），底座冻结，把接地能力放进"最后几层"
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
N=layerft4-ground-abstain-b100-lr5e-6
mkdir -p "$E/board"

echo "== [$(date '+%F %T')] 等工具修复臂完成"
for i in $(seq 1 120); do [ -f /root/_tool_repair.done ] && break; sleep 30; done
bash /root/_kill_bots_002.sh >> /dev/null 2>&1 || true

echo "== 训练最后 4 层（860 步 lr5e-6，底座冻结）"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p.pt" \
  --sft /root/autodl-tmp/ground_abstain_final_v1.jsonl --out "$C/sft_${N}.pt" --steps 860 \
  --pack 1 --batch 8 --seq 1024 --log-every 20 --lr 5e-6 --warmup 20 --train-last 4 > /root/_sft_${N}.log 2>&1
echo "  train rc=$?"
for f in rag3_none rag3_relevant rag3_irrelevant; do
  CUDA_VISIBLE_DEVICES=0 $PY -u /root/probe_own.py --ckpt "$C/sft_${N}.pt" --items /root/autodl-tmp/${f}.json \
    --max-new 300 --out "$E/${N}_${f}.json" > /root/_eval_${N}_${f}.log 2>&1
  echo "  $f rc=$?"
done
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/board/sft_${N}_610.jsonl" > /root/_eval_${N}_610.log 2>&1
echo "  610 rc=$? $(date '+%F %T')"
bash /root/_supervise_bots.sh >> /root/_supervise.log 2>&1
touch /root/_layerft.done
echo "== [$(date '+%F %T')] B 方案完成"
