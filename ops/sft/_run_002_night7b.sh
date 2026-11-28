#!/bin/bash
# 002 night7b：加料版（V4/V9 + API 工具/COT 池）工具-heavy 完整 SFT → honest-v2 → 8K theta=100k
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
mkdir -p "$E/board"

run_arm() {
  name=$1; init=$2; data=$3; steps=$4; lr=$5
  echo "== [$(date '+%F %T')] SFT $name（init=$init，${steps} 步，lr=$lr）"
  CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$init" \
    --sft "$data" --out "$C/sft_${name}.pt" --steps "$steps" --pack 1 --batch 8 --seq 1024 \
    --log-every 200 --lr "$lr" --warmup 100 > /root/_sft_${name}.log 2>&1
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

T_STEPS=$(cat /root/autodl-tmp/_toolcot_v2_steps.txt 2>/dev/null || echo 10000)
HO_STEPS=$(cat /root/autodl-tmp/_honest_v2_steps.txt 2>/dev/null || echo 141)

# 0) honest-v2 先跑（短），再跑大臂？——大臂要在上午出分，先跑大臂
run_arm toolcot-v2-b100-lr2.5e-6 "$C/base100p.pt" /root/autodl-tmp/ladder_toolcot_v2.jsonl "$T_STEPS" 2.5e-6
touch /root/_toolcot_v2.done

run_arm honest-v2-b100-lr1e-6 "$C/sft_safety-boost-b100-lr1e-6.pt" /root/autodl-tmp/ladder_honest_v2.jsonl "$HO_STEPS" 1e-6
touch /root/_honest_v2.done

echo "== [$(date '+%F %T')] 8K CPT theta=100k：120M token"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_ctx_extend_8k.py --init "$C/base100p.pt" \
  --out "$C/base100p_8k_theta100k.pt" --tokens 120000000 --profiles longdoc_books,longdoc_ultrafine \
  --seq 8192 --bs 2 --lr 2e-5 --warmup 200 --theta 100000 --log-every 100 \
  > /root/_ctx8k_theta100k.log 2>&1
echo "  8k-cpt rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_needle8k.py --ckpt "$C/base100p_8k_theta100k.pt" \
  --name base100p_8k_theta100k --bench both --out "$E/needle8k_base100p_8k_theta100k.json" \
  > /root/_eval_base100p_8k_theta100k_needle.log 2>&1
echo "  needle rc=$? $(date '+%F %T')"
touch /root/_night7b.done
echo "== [$(date '+%F %T')] night7b 全部完成"
