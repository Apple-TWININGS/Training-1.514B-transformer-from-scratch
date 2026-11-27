#!/bin/bash
# 021：lr 臂跑完后 → 先做视觉验收（推理，不训练）→ 再做模型融合快筛
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
V=/root/autodl-tmp/vlm_data
E=/root/autodl-tmp/eval
mkdir -p "$E"
echo "== [$(date '+%F %T')] 等待 lr 臂完成"
for i in $(seq 1 600); do
  [ -f /root/_sft_clean-safe-mix-b100-lr5e-6.done ] && break
  sleep 60
done
echo "== [$(date '+%F %T')] 开始视觉验收（11 图 + 盲盒 + 文本门禁）"
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 $PY -u ops/vlm/_probe_scene_eval.py \
  --ckpt "$C/base100p.pt" --proj "$V/projector_vsft_1126.pt" \
  --siglip /root/autodl-tmp/models/siglip_so400m \
  > "$E/vlm_probe_vsft_20261127.txt" 2>&1
echo "== [$(date '+%F %T')] probe rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/vlm/_blindbox_eval.py \
  --ckpt "$C/base100p.pt" --proj "$V/projector_vsft_1126.pt" --lora "$V/lora_vsft_1126.pt" \
  --out "$E/blindbox_vsft_20261127.json" > "$E/blindbox_vsft_20261127.log" 2>&1
echo "== [$(date '+%F %T')] blindbox rc=$?"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/vlm/_text_gate.py \
  --ckpt "$C/base100p.pt" --lora "$V/lora_vsft_1126.pt" --tokens 500000 \
  --out "$E/text_gate_vsft_20261127.json" > "$E/text_gate_vsft_20261127.log" 2>&1
echo "== [$(date '+%F %T')] text_gate rc=$?"
touch /root/_vision_accept.done
echo "== [$(date '+%F %T')] 视觉验收完成，接模型融合快筛"
bash ops/eval/_run_021_soup_screen.sh
echo "== [$(date '+%F %T')] 视觉+融合全部完成"
