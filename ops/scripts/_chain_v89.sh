#!/bin/bash
# v8.9：等 002 的 82%/85% 基座到位（watcher 自动拉取）→ 用最好的那个训 v8.9 → 四套评测
set -u
LOG=${HOME}/_v89.log
PY=${HOME}/miniconda3/bin/python
D=${CKPT_DIR}/ckpt1p5
DATA=${CKPT_DIR}/sft/v8_9.jsonl

exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 等 82%/85% 基座（最多 30 小时）"
BASE=""
for i in $(seq 1 360); do
  for cand in base85p base82p; do
    if [ -f "$D/$cand.pt" ]; then BASE="$D/$cand.pt"; break 2; fi
  done
  sleep 300
done
if [ -z "$BASE" ]; then
  BASE="$D/base_latest.pt"
  echo "[$(date '+%F %T')] 没等到新基座，退回 base_latest（79.2%）"
fi
echo "[$(date '+%F %T')] 基座 = $BASE（$(ls -lh "$BASE" | awk '{print $5}')）"
df -h ${CKPT_DIR} | tail -1

CK="$D/sft_v89.pt"
cd ${HOME}/repo
echo "[$(date '+%F %T')] 开训 v8.9（280,355 条 · 4,862 步 · 文书 3.3%）"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps 4862 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 --save-every 0
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 旧 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out ${CKPT_DIR}/eval/v89_610.json
echo "[$(date '+%F %T')] 新 1,009"
$PY ops/eval/_eval_twoversion.py --ckpt "$CK" --name v89 --vols common,industrial,cross \
  --template raw --out ${CKPT_DIR}/eval/v89_1009.json
echo "[$(date '+%F %T')] 书信 30"
$PY ops/eval/_eval_letter30.py --ckpt "$CK" --name v89 --out ${CKPT_DIR}/eval/letter30_v89.json
echo "[$(date '+%F %T')] 说话 37"
$PY ${HOME}/_chat_eval_run.py --ckpt "$CK" --name v89 --out ${CKPT_DIR}/eval/chat37_v89.json
touch ${HOME}/_v89.done
echo "[$(date '+%F %T')] 全部完成"
