#!/bin/bash
# v8.14：等 v8.13 跑完 → 领域+技术+代码+COT+工具版 → 四套评测
set -u
LOG=${HOME}/_v814.log
PY=${HOME}/miniconda3/bin/python
D=${CKPT_DIR}/ckpt1p5
E=${CKPT_DIR}/eval
DATA=${CKPT_DIR}/sft/v8_14.jsonl
BASE="$D/base80p.pt"
CK="$D/sft_v814.pt"

exec >> "$LOG" 2>&1
cd ${HOME}/repo || exit 1
echo "===================== v8.14 [$(date '+%F %T')] ====================="
for i in $(seq 1 240); do
  [ -f ${HOME}/_v813.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] v8.13 状态：$(ls ${HOME}/_v813.done 2>/dev/null || echo 超时未完成，仍然开始)"
echo "v8.13 结果："
cat "$E/v813_610.json" 2>/dev/null | tail -22
grep -E "书信|v813" ${HOME}/_v813.log 2>/dev/null | tail -4

ls -lh "$DATA" || { echo "缺数据，先建"; $PY -u ops/sft/_build_v8_14.py; }

EPOCHS=3     # v4/v5soft 都跑了 5 个 epoch（6h+）；这里取 3 个 epoch ≈ 5.8h
STEPS=$($PY ${HOME}/_steps_v814.py "$DATA" "$EPOCHS")
echo "[$(date '+%F %T')] 打包步数 $STEPS（$EPOCHS 遍）"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps "$STEPS" --pack 1 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 \
  --save-every 0 --log-every 100
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 说话 37"
$PY ${HOME}/_chat_eval_run.py --ckpt "$CK" --name v814 --out "$E/chat37_v814.json"
echo "[$(date '+%F %T')] 书信 30"
$PY ops/eval/_eval_letter30.py --ckpt "$CK" --name v814 --out "$E/letter30_v814.json"
echo "[$(date '+%F %T')] 旧 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out "$E/v814_610.json"
echo "[$(date '+%F %T')] 新 1,009"
$PY ops/eval/_twoversion.py --ckpt "$CK" --name v814 --vols common,industrial,cross \
  --template raw --out "$E/v814_1009.json" 2>/dev/null || true
touch ${HOME}/_v814.done
echo "[$(date '+%F %T')] ==== v8.14 全部完成 ===="
