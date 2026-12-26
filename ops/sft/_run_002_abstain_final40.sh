#!/bin/bash
# 002: 最终 abstain 臂（grounding + 多模板负例 + 40% 三类 replay）
set -u
cd ${HOME}/repo || exit 2
PY=${HOME}/miniconda3/bin/python
C=${CKPT_DIR}/ckpt_100p
E=${CKPT_DIR}/eval
N=ground-abstain-replay40-b100-lr1e-6
mkdir -p "$E/board"

echo "== [$(date '+%F %T')] 等 grounding-only 对照完成"
for i in $(seq 1 120); do [ -f ${HOME}/_ground_only.done ] && break; sleep 30; done
bash ${HOME}/_kill_bots_002.sh >> /dev/null 2>&1 || true

echo "== 构建最终数据"
$PY -u ${HOME}/_build_final_abstain_data.py

STEPS=860
echo "== 训练 ${STEPS} 步 lr1e-6"
CUDA_VISIBLE_DEVICES=0 $PY -u ops/train/_sft_from_ckpt_051.py --init "$C/base100p.pt" \
  --sft ${CKPT_DIR}/ground_abstain_final_v1.jsonl --out "$C/sft_${N}.pt" --steps "$STEPS" \
  --pack 1 --batch 8 --seq 1024 --log-every 20 --lr 1e-6 --warmup 30 > ${HOME}/_sft_${N}.log 2>&1
echo "  train rc=$?"
for f in rag3_none rag3_relevant rag3_irrelevant; do
  CUDA_VISIBLE_DEVICES=0 $PY -u ${HOME}/probe_own.py --ckpt "$C/sft_${N}.pt" --items ${CKPT_DIR}/${f}.json \
    --max-new 300 --out "$E/${N}_${f}.json" > ${HOME}/_eval_${N}_${f}.log 2>&1
  echo "  $f rc=$?"
done
CUDA_VISIBLE_DEVICES=0 $PY -u ops/eval/_board610_run.py --ckpt "$C/sft_${N}.pt" \
  --out "$E/board/sft_${N}_610.jsonl" > ${HOME}/_eval_${N}_610.log 2>&1
echo "  610 rc=$? $(date '+%F %T')"
bash ${HOME}/_supervise_bots.sh >> ${HOME}/_supervise.log 2>&1
touch ${HOME}/_abstain_final40.done
echo "== [$(date '+%F %T')] 完成"
