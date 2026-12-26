#!/bin/bash
# V10：86% 基座（base86p.pt）+ v8_16c 清洗数据 + v10 补课块，3 遍
set -u
LOG=${HOME}/_v10.log
PY=${HOME}/miniconda3/bin/python
D=${CKPT_DIR}/ckpt1p5
E=${CKPT_DIR}/eval
BASE="$D/base86p.pt"
DATA=${CKPT_DIR}/sft/v10.jsonl
CK="$D/sft_v10.pt"
EPOCHS=3

exec >> "$LOG" 2>&1
cd ${HOME}/repo || exit 1
echo "===================== V10 [$(date '+%F %T')] ====================="

# 等 86% 基座
for i in $(seq 1 600); do
  [ -f ${HOME}/_base86.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] base86 到位? $(ls ${HOME}/_base86.done 2>/dev/null || echo 超时)"
ls -lh "$BASE" "$DATA" || { echo "缺文件，退出"; exit 1; }

STEPS=$($PY ${HOME}/_steps_v814.py "$DATA" "$EPOCHS")
echo "[$(date '+%F %T')] 数据 $(wc -l < "$DATA") 条 · 步数 $STEPS（$EPOCHS 遍）"
rm -f "$CK"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps "$STEPS" --pack 1 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 \
  --save-every 0 --log-every 200
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 说话 37"
$PY ${HOME}/_chat_eval_run.py --ckpt "$CK" --name v10 --out "$E/chat37_v10.json"
echo "[$(date '+%F %T')] 书信 30"
$PY ops/eval/_eval_letter30.py --ckpt "$CK" --name v10 --out "$E/letter30_v10.json"
echo "[$(date '+%F %T')] 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out "$E/v10_610.json"
touch ${HOME}/_v10.done
echo "[$(date '+%F %T')] ==== V10 全部完成 ===="
