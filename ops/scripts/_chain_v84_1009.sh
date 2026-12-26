#!/bin/bash
# 等 v8.4×60% 训完 → 跑**新尺 1,009 题**（common 679 + industrial 230 + cross 100）
set -u
LOG=${HOME}/_v84_1009.log
PY=${HOME}/miniconda3/bin/python
CK=${CKPT_DIR}/ckpt1p5/sft_v84_on60p.pt

exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 等 ${HOME}/_v84_60p.done"
for i in $(seq 1 300); do
  [ -f ${HOME}/_v84_60p.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] 训练+老610 结束标记：$(ls ${HOME}/_v84_60p.done 2>/dev/null || echo 无)"

if [ ! -f "$CK" ]; then
  echo "[$(date '+%F %T')] ❌ 缺 $CK，终止"; exit 1
fi

cd ${HOME}/repo
echo "[$(date '+%F %T')] 新尺 1,009 题"
$PY ops/eval/_eval_twoversion.py --ckpt "$CK" --name v84_on60p \
    --vols common,industrial,cross --template raw \
    --out ${CKPT_DIR}/eval/v84_60p_1009.json
echo "[$(date '+%F %T')] 1009 rc=$?"
touch ${HOME}/_v84_1009.done
echo "[$(date '+%F %T')] 全部完成"
