#!/bin/bash
# v8.13：等 v8.12 跑完 → 书信块加强版（doc_write 去重 + 书信 180×2）→ 四套评测
set -u
LOG=${HOME}/_v813.log
PY=${HOME}/miniconda3/bin/python
D=${CKPT_DIR}/ckpt1p5
E=${CKPT_DIR}/eval
DATA=${CKPT_DIR}/sft/v8_13.jsonl
BASE="$D/base80p.pt"
CK="$D/sft_v813.pt"

exec >> "$LOG" 2>&1
cd ${HOME}/repo || exit 1
echo "===================== v8.13 [$(date '+%F %T')] ====================="
for i in $(seq 1 240); do
  [ -f ${HOME}/_v812.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] v8.12 状态：$(ls ${HOME}/_v812.done 2>/dev/null || echo 超时未完成，仍然开始)"
echo "v8.12 结果："
cat "$E/v810_610.json" 2>/dev/null | head -6
cat "$E/v812_610.json" 2>/dev/null | head -22
grep -E "书信|chat37|v812:" ${HOME}/_v812.log 2>/dev/null | tail -5

echo "[$(date '+%F %T')] 建 v8.13"
$PY -u ops/sft/_build_v8_13.py
ls -lh "$DATA"

STEPS=$($PY - <<PY
import json
toks = 0
for line in open('$DATA', encoding='utf-8'):
    line = line.strip()
    if not line: continue
    r = json.loads(line)
    toks += (len(str(r.get('prompt') or '')) + len(str(r.get('answer') or ''))) / 1.6
print(int(toks / (8 * 1024)))
PY
)
echo "[$(date '+%F %T')] 打包步数 $STEPS（1 遍）"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps "$STEPS" --pack 1 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 \
  --save-every 0 --log-every 100
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 书信 30（重点）"
$PY ops/eval/_eval_letter30.py --ckpt "$CK" --name v813 --out "$E/letter30_v813.json"
echo "[$(date '+%F %T')] 说话 37"
$PY ${HOME}/_chat_eval_run.py --ckpt "$CK" --name v813 --out "$E/chat37_v813.json"
echo "[$(date '+%F %T')] 旧 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out "$E/v813_610.json"
touch ${HOME}/_v813.done
echo "[$(date '+%F %T')] ==== v8.13 全部完成 ===="
