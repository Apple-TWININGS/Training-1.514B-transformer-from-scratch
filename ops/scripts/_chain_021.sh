#!/bin/bash
# 021 收尾链（2026-11-22）：等 v8.3 出分 → 做「v8.3 + chat_patch 补课」→ 前后对答对比 → 打完成标记
set -u
LOG=${HOME}/_chain_021.log
CK=${CKPT_DIR}/ckpt1p5/sft_v83.pt
OUT=${CKPT_DIR}/ckpt1p5/sft_v83_patch.pt
exec >> "$LOG" 2>&1

echo "[$(date '+%F %T')] 链启动：等 ${HOME}/_eval_v83_auto.done"
for i in $(seq 1 300); do
  [ -f ${HOME}/_eval_v83_auto.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] 出分阶段结束（done 标记：$(ls ${HOME}/_eval_v83_auto.done 2>/dev/null || echo 无)）"
ls -l ${CKPT_DIR}/eval/v83_610.json ${CKPT_DIR}/eval/v83_en150.json 2>/dev/null

if [ ! -f "$CK" ]; then
  echo "[$(date '+%F %T')] ❌ 没有 $CK，链路终止"
  touch ${HOME}/_021_done.flag
  exit 1
fi

echo "[$(date '+%F %T')] ① chat_patch 补课（1,000 步 · batch16 · lr3e-6）"
${HOME}/miniconda3/bin/python -u ${HOME}/_sft_patch.py \
  --init "$CK" --sft ${HOME}/chat_patch.jsonl --out "$OUT" \
  --steps 1000 --batch 16 --seq 512 --lr 3e-6 --warmup 50
echo "[$(date '+%F %T')] ① rc=$?"

echo "[$(date '+%F %T')] ② v8.3 vs v8.3+补课 对答对比"
${HOME}/miniconda3/bin/python -u ${HOME}/_chat_page_cmp.py --device cuda \
  --prompts ${HOME}/_cmp_prompts.json \
  --ckpts v83="$CK" v83_patch="$OUT" \
  --out ${HOME}/_cmp_v83.json
echo "[$(date '+%F %T')] ② rc=$?"

touch ${HOME}/_021_done.flag
echo "[$(date '+%F %T')] 全部完成"
