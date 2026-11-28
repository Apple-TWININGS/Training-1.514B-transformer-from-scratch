#!/bin/bash
# 002 night11：v8.3+补课『工具补课 14k』补丁 × 100% 基座
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
mkdir -p "$E/board"

echo "== [$(date '+%F %T')] 等 night10（视觉负例微调）完成"
for i in $(seq 1 1200); do [ -f /root/_night10.done ] && break; sleep 60; done

N=toolpatch-v83-b100-lr2.5e-6
ST=$(cat /root/autodl-tmp/_toolpatch_steps.txt 2>/dev/null || echo 7952)
echo "== [$(date '+%F %T')] 工具补丁臂：chatfix 122,667 + 补课 8,151（去重后）· ${ST} 步 · lr 2.5e-6"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p.pt" \
  --sft /root/autodl-tmp/ladder_toolpatch_v83.jsonl --out "$C/sft_${N}.pt" --steps "$ST" \
  --pack 1 --batch 8 --seq 1024 --log-every 200 --lr 2.5e-6 --warmup 100 > /root/_sft_${N}.log 2>&1
echo "  train rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/board/sft_${N}_610.jsonl" > /root/_eval_${N}_610.log 2>&1
echo "  610 rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_letter30.py --ckpt "$C/sft_${N}.pt" --name "$N" \
  --out "$E/letter30_${N}.json" > /root/_eval_${N}_letter.log 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_en.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/en150_${N}.json" > /root/_eval_${N}_en.log 2>&1
echo "  evals rc=$? $(date '+%F %T')"
touch /root/_toolpatch.done
touch /root/_night11.done
echo "== [$(date '+%F %T')] night11 完成"
