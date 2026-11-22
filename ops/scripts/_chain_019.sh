#!/bin/bash
# 019 收尾链（2026-11-22）：等 B 臂（v6d + S16 配方）训完 → 四臂同题对答对比 → 打完成标记
set -u
LOG=/root/_chain_019.log
OUT=/root/autodl-tmp/ours/sft_v6d_s16recipe.pt
exec >> "$LOG" 2>&1

echo "[$(date '+%F %T')] 链启动：等 $OUT"
for i in $(seq 1 240); do
  [ -f "$OUT" ] && break
  sleep 60
done
echo "[$(date '+%F %T')] B 臂状态：$(ls -l "$OUT" 2>/dev/null || echo 未生成)"

echo "[$(date '+%F %T')] 四臂对答对比（v4 / v4+chat_patch / v6d / v6d+S16配方）"
cd /root/cmp && /root/miniconda3-py311/bin/python -u _chat_page_cmp.py --device cuda \
  --prompts /root/cmp/prompts.json \
  --ckpts v4=/root/autodl-tmp/ours/sft_v4.pt \
          v4_patch=/root/autodl-tmp/ours/sft_v4_chatpatch.pt \
          v6d=/root/autodl-tmp/ours/sft_v6d.pt \
          v6d_s16="$OUT" \
  --out /root/cmp/cmp_treat.json
echo "[$(date '+%F %T')] 对比 rc=$?"

touch /root/_019_done.flag
echo "[$(date '+%F %T')] 全部完成"
