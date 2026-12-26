#!/bin/bash
# v8.11：等 v8.10 跑完 → 用蒸馏为主体训 → 四套评测（打包模式，1 遍）
set -u
LOG=${HOME}/_v811.log
PY=${HOME}/miniconda3/bin/python
D=${CKPT_DIR}/ckpt1p5
E=${CKPT_DIR}/eval
DATA=${CKPT_DIR}/sft/v8_11.jsonl
BASE="$D/base80p.pt"
CK="$D/sft_v811.pt"
EPOCHS="${EPOCHS:-1}"

exec >> "$LOG" 2>&1
cd ${HOME}/repo || exit 1
echo "===================== v8.11 [$(date '+%F %T')] ====================="
echo "等 v8.10 结束（最多 180 分钟）"
for i in $(seq 1 180); do
  [ -f ${HOME}/_v810.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] v8.10 状态：$(ls ${HOME}/_v810.done 2>/dev/null || echo 超时未完成，仍然开始)"
echo "v8.10 结果："
cat "$E/v810_610.json" 2>/dev/null | head -20
grep -E "书信|chat37|v810" ${HOME}/_v810.log 2>/dev/null | tail -6

echo "[$(date '+%F %T')] 建 v8.11 数据"
ls -lh "$DATA" 2>/dev/null || $PY -u ops/sft/_build_v8_11.py
ls -lh "$DATA"

STEPS=$($PY - <<PY
import json
toks = 0
for line in open('$DATA', encoding='utf-8'):
    line = line.strip()
    if not line: continue
    r = json.loads(line)
    toks += (len(str(r.get('prompt') or '')) + len(str(r.get('answer') or ''))) / 1.6
print(int(toks * $EPOCHS / (8 * 1024)))
PY
)
echo "[$(date '+%F %T')] 打包步数 $STEPS（${EPOCHS} 遍）"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps "$STEPS" --pack 1 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 \
  --save-every 0 --log-every 100
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 说话 37"
$PY ${HOME}/_chat_eval_run.py --ckpt "$CK" --name v811 --out "$E/chat37_v811.json"
echo "[$(date '+%F %T')] 书信 30"
$PY ops/eval/_eval_letter30.py --ckpt "$CK" --name v811 --out "$E/letter30_v811.json"
echo "[$(date '+%F %T')] 旧 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out "$E/v811_610.json"
echo "[$(date '+%F %T')] 新 1,009"
$PY ops/eval/_eval_twoversion.py --ckpt "$CK" --name v811 --vols common,industrial,cross \
  --template raw --out "$E/v811_1009.json"
touch ${HOME}/_v811.done
echo "[$(date '+%F %T')] ==== v8.11 全部完成 ===="
