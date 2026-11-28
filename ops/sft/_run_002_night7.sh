#!/bin/bash
# 002 night7：工具-heavy 完整 SFT → honest-v2 续训 → 8K theta=100k CPT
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

TH_STEPS=$(cat /root/autodl-tmp/_tool_heavy_steps.txt 2>/dev/null || echo 8235)
HO_STEPS=$(cat /root/autodl-tmp/_honest_v2_steps.txt 2>/dev/null || echo 141)

# 1) 工具-heavy 完整 SFT（从 100% 底座，tool 占比 ~12%）
run_arm tool-heavy-b100-lr2.5e-6 "$C/base100p.pt" /root/autodl-tmp/ladder_tool_heavy.jsonl "$TH_STEPS" 2.5e-6
touch /root/_tool_heavy.done

# 2) honest-v2 续训（从安全 305 底座）
run_arm honest-v2-b100-lr1e-6 "$C/sft_safety-boost-b100-lr1e-6.pt" /root/autodl-tmp/ladder_honest_v2.jsonl "$HO_STEPS" 1e-6
touch /root/_honest_v2.done

# 3) 8K CPT，theta=100k（温和位置编码）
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
touch /root/_night7.done
echo "== [$(date '+%F %T')] night7 全部完成"
