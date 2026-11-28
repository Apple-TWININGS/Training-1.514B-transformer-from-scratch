#!/bin/bash
# 002 夜间第五轮：视觉 tuned 验收（盲盒/11 图）→ 8K-SFT v2（theta 修复后重跑）
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
V=/root/autodl-tmp/vlm_data2
Z=/root/.cache/huggingface/hub/models--google--siglip-so400m-patch14-384/snapshots/9fdffc58afc957d1a03a25b10dba0329ab15c2a3
mkdir -p "$Z" /root/.cache/huggingface/hub/models--google--siglip-so400m-patch14-384/refs
ln -sf /root/autodl-tmp/models/siglip_so400m/config.json "$Z/config.json"
ln -sf /root/autodl-tmp/models/siglip_so400m/model.safetensors "$Z/model.safetensors"
ln -sf /root/autodl-tmp/models/siglip_so400m/preprocessor_config.json "$Z/preprocessor_config.json"
ln -sf /root/autodl-tmp/models/siglip_so400m/tokenizer.json "$Z/tokenizer.json"
ln -sf /root/autodl-tmp/models/siglip_so400m/tokenizer_config.json "$Z/tokenizer_config.json"
ln -sf /root/autodl-tmp/models/siglip_so400m/special_tokens_map.json "$Z/special_tokens_map.json"
ln -sf /root/autodl-tmp/models/siglip_so400m/spiece.model "$Z/spiece.model"
echo 9fdffc58afc957d1a03a25b10dba0329ab15c2a3 > /root/.cache/huggingface/hub/models--google--siglip-so400m-patch14-384/refs/main

echo "== [$(date '+%F %T')] 等待修复补课臂完成"
for i in $(seq 1 600); do [ -f /root/_night4.done ] && break; sleep 60; done

echo "== [$(date '+%F %T')] 视觉 tuned 验收：盲盒 + 11 图"
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/vlm/_blindbox_eval.py --ckpt "$C/base100p.pt" \
  --proj "$V/projector_vsft_v3.pt" --lora "$V/lora_vsft_v3.pt" --siglip /root/autodl-tmp/models/siglip_so400m \
  --rp 1.3 --ban 3 --max-new 64 --out "$E/blindbox_vsft_v3_tuned.json" > "$E/blindbox_vsft_v3_tuned2.log" 2>&1
echo "blindbox rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/vlm/_probe_scene_eval.py --ckpt "$C/base100p.pt" \
  --proj "$V/projector_vsft_v3.pt" --siglip /root/autodl-tmp/models/siglip_so400m --rp 1.3 --ban 3 --max-new 48 \
  > "$E/vlm_probe_vsft_v3_tuned.txt" 2>&1
echo "probe rc=$?"
touch /root/_vision_tuned.done

N=clean-safe-mix-b8k-v2-lr2.5e-6
echo "== [$(date '+%F %T')] 8K-SFT v2（theta 修复后）：base100p_8k + chatfix 数据 7697 步"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p_8k.pt" \
  --sft /root/autodl-tmp/ladder_chatfix_b100.jsonl --out "$C/sft_${N}.pt" --steps 7697 --pack 1 --batch 8 --seq 1024 \
  --log-every 200 --lr 2.5e-6 --warmup 100 > /root/_sft_8ksft_v2.log 2>&1
echo "8k-sft-v2 train rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" --out "$E/board/sft_${N}_610.jsonl" > /root/_eval_${N}_610.log 2>&1
echo "8k-sft-v2 610 rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_eval_needle8k.py --ckpt "$C/sft_${N}.pt" --name "$N" --bench both \
  --out "$E/needle8k_${N}.json" > /root/_eval_${N}_needle.log 2>&1
echo "8k-sft-v2 needle rc=$?"
touch /root/_night5.done
echo "== [$(date '+%F %T')] 第五轮全部完成"
