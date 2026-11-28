#!/bin/bash
# 002: 最终 abstain 臂（grounding + 多模板负例 + 40% 三类 replay）
set -u
cd /root/repo || exit 2
PY=/root/miniconda3/bin/python
C=/root/autodl-tmp/ckpt_100p
E=/root/autodl-tmp/eval
N=ground-abstain-replay40-b100-lr1e-6
mkdir -p "$E/board"

echo "== [$(date '+%F %T')] 等 grounding-only 对照完成"
for i in $(seq 1 120); do [ -f /root/_ground_only.done ] && break; sleep 30; done
bash /root/_kill_bots_002.sh >> /dev/null 2>&1 || true

echo "== 构建最终数据"
$PY -u /root/_build_final_abstain_data.py

STEPS=860
echo "== 训练 ${STEPS} 步 lr1e-6"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p.pt" \
  --sft /root/autodl-tmp/ground_abstain_final_v1.jsonl --out "$C/sft_${N}.pt" --steps "$STEPS" \
  --pack 1 --batch 8 --seq 1024 --log-every 20 --lr 1e-6 --warmup 30 > /root/_sft_${N}.log 2>&1
echo "  train rc=$?"
for f in rag3_none rag3_relevant rag3_irrelevant; do
  CUDA_VISIBLE_DEVICES=0 $PY -u /root/probe_own.py --ckpt "$C/sft_${N}.pt" --items /root/autodl-tmp/${f}.json \
    --max-new 300 --out "$E/${N}_${f}.json" > /root/_eval_${N}_${f}.log 2>&1
  echo "  $f rc=$?"
done
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/board/sft_${N}_610.jsonl" > /root/_eval_${N}_610.log 2>&1
echo "  610 rc=$? $(date '+%F %T')"
bash /root/_supervise_bots.sh >> /root/_supervise.log 2>&1
touch /root/_abstain_final40.done
echo "== [$(date '+%F %T')] 完成"
