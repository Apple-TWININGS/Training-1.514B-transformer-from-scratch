#!/bin/bash
# 019 并行跑：工具补丁臂 → 综合平衡臂（等 base100p 传完）
set -u
cd /root/repo || exit 2
PY=/root/miniconda3-py311/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
mkdir -p "$E/board"
BASE=$C/base100p.pt
WANT=18163940451

echo "== [$(date '+%F %T')] 等待 base100p 传输完成"
for i in $(seq 1 240); do
  SZ=$(stat -c %s "$BASE" 2>/dev/null || echo 0)
  [ "$SZ" = "$WANT" ] && break
  sleep 30
done
SZ=$(stat -c %s "$BASE" 2>/dev/null || echo 0)
echo "base size: $SZ"
[ "$SZ" = "$WANT" ] || { echo "BASE INCOMPLETE"; exit 3; }

run_arm() {
  name=$1; data=$2; steps=$3; mix=${4:-}
  echo "== [$(date '+%F %T')] SFT $name（${steps} 步）"
  if [ -n "$mix" ]; then
    CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" \
      --sft "$data" --out "$C/sft_${name}.pt" --steps "$steps" --pack 1 --batch 8 --seq 1024 \
      --log-every 200 --lr 2.5e-6 --warmup 100 --mix "$mix" > /root/_sft_${name}.log 2>&1
  else
    CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" \
      --sft "$data" --out "$C/sft_${name}.pt" --steps "$steps" --pack 1 --batch 8 --seq 1024 \
      --log-every 200 --lr 2.5e-6 --warmup 100 > /root/_sft_${name}.log 2>&1
  fi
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

ST1=$(cat /root/autodl-tmp/_toolpatch_steps.txt 2>/dev/null || echo 7952)
run_arm toolpatch-v83-b100-lr2.5e-6 /root/autodl-tmp/ladder_toolpatch_v83.jsonl "$ST1"
touch /root/_toolpatch_019.done

MIX='{"tool*":2.5,"safety*":2.5,"crisis":2.5,"honest*":2.0,"identity*":2.0,"legal*":1.2,"law*":1.2,"contract*":1.2,"cot*":1.2,"gsm8k*":1.2,"empathy*":1.5,"chat_multi*":1.2,"fmt*":2.0,"code*":0.8,"knowledge":0.9,"know":0.9,"default":1.0}'
ST2=$(cat /root/autodl-tmp/_balanced_steps.txt 2>/dev/null || echo 11000)
run_arm balanced-v1-b100-lr2.5e-6 /root/autodl-tmp/ladder_balanced_v1.jsonl "$ST2" "$MIX"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_gsm8k_cn.py --ckpt "$C/sft_balanced-v1-b100-lr2.5e-6.pt" \
  --name balanced-v1 --data /root/autodl-tmp/gsm8k_cn_eval.jsonl --out "$E/gsm8k_cn_balanced-v1.json" \
  > /root/_eval_balanced_gsm.log 2>&1
echo "  gsm8k rc=$?"
touch /root/_balanced_019.done
touch /root/_019_done
echo "== [$(date '+%F %T')] 019 全部完成"
