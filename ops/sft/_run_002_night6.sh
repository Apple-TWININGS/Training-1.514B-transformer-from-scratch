#!/bin/bash
# 002 夜间第六轮：下一轮 SFT —— 工具-only 臂 → 诚实-only 臂（从 safety-boost 305 出发）
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
BASE=$C/sft_safety-boost-b100-lr1e-6.pt
mkdir -p "$E/board"

echo "== [$(date '+%F %T')] 等第五轮（视觉 tuned + 8K-SFT v2）完成"
for i in $(seq 1 900); do [ -f /root/_night5.done ] && break; sleep 60; done

run_arm() {
  name=$1; data=$2; steps=$3
  echo "== [$(date '+%F %T')] SFT $name：$data · ${steps} 步"
  CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" \
    --sft "$data" --out "$C/sft_${name}.pt" --steps "$steps" --pack 1 --batch 8 --seq 1024 \
    --log-every 50 --lr 1e-6 --warmup 30 > /root/_sft_${name}.log 2>&1
  echo "  train rc=$?"
  CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${name}.pt" \
    --out "$E/board/sft_${name}_610.jsonl" > /root/_eval_${name}_610.log 2>&1
  echo "  610 rc=$?"
  CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_letter30.py --ckpt "$C/sft_${name}.pt" --name "$name" \
    --out "$E/letter30_${name}.json" > /root/_eval_${name}_letter.log 2>&1
  CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_en.py --ckpt "$C/sft_${name}.pt" \
    --out "$E/en150_${name}.json" > /root/_eval_${name}_en.log 2>&1
  echo "  evals rc=$? $(date '+%F %T')"
}

TOOL_STEPS=$(cat /root/_tool_fix_steps.txt 2>/dev/null || echo 269)
HONEST_STEPS=$(cat /root/_honest_fix_steps.txt 2>/dev/null || echo 114)
run_arm tool-fix-b100-lr1e-6 /root/autodl-tmp/ladder_tool_fix.jsonl "$TOOL_STEPS"
run_arm honest-fix-b100-lr1e-6 /root/autodl-tmp/ladder_honest_fix.jsonl "$HONEST_STEPS"
touch /root/_night6.done
echo "== [$(date '+%F %T')] 第六轮全部完成"
