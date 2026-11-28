#!/bin/bash
# 002 night10：视觉"室外无地标负例"修复微调 → 盲盒/11图/文本门禁
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
V2=/root/autodl-tmp/vlm_data2
V3=/root/autodl-tmp/vlm_data3
S=/root/autodl-tmp/from051/vlm_scene
mkdir -p "$V3"

echo "== [$(date '+%F %T')] 等 night9（平衡臂）完成"
for i in $(seq 1 1200); do [ -f /root/_night9.done ] && break; sleep 60; done

echo "== [$(date '+%F %T')] 视觉负例微调：generic=allava+室外负例×2，landmark-weight 0.3"
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/vlm/train_visual_sft.py --ckpt "$C/base100p.pt" \
  --siglip /root/autodl-tmp/models/siglip_so400m \
  --generic "$S/mixed_generic.jsonl" --landmark "$S/landmark/landmark_pairs.jsonl" \
  --init-proj "$V2/projector_vsft_v3.pt" --init-lora "$V2/lora_vsft_v3.pt" \
  --out-proj "$V3/projector_vsft_v4.pt" --out-lora "$V3/lora_vsft_v4.pt" \
  --steps 4000 --batch 4 --lr-proj 1e-4 --lr-lora 5e-5 --landmark-weight 0.3 --max-ans 96 \
  --log-every 200 > /root/_vlm_tune_v4.log 2>&1
echo "  vlm tune rc=$? $(date '+%F %T')"

CUDA_VISIBLE_DEVICES=0 $PY -u ops/vlm/_blindbox_eval.py --ckpt "$C/base100p.pt" \
  --proj "$V3/projector_vsft_v4.pt" --lora "$V3/lora_vsft_v4.pt" --siglip /root/autodl-tmp/models/siglip_so400m \
  --rp 1.3 --ban 3 --max-new 64 --out "$E/blindbox_vsft_v4.json" > "$E/blindbox_vsft_v4.log" 2>&1
echo "  blindbox rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/vlm/_probe_scene_eval.py --ckpt "$C/base100p.pt" \
  --proj "$V3/projector_vsft_v4.pt" --siglip /root/autodl-tmp/models/siglip_so400m --rp 1.3 --ban 3 --max-new 48 \
  > "$E/vlm_probe_vsft_v4.txt" 2>&1
echo "  probe rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/vlm/_text_gate.py --ckpt "$C/base100p.pt" --lora "$V3/lora_vsft_v4.pt" \
  --tokens 500000 --out "$E/text_gate_vsft_v4.json" > "$E/text_gate_vsft_v4.log" 2>&1
echo "  text gate rc=$?"
touch /root/_vision_neg.done
touch /root/_night10.done
echo "== [$(date '+%F %T')] night10 完成"
