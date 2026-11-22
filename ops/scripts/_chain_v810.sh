#!/bin/bash
# v8.10：base80p + 干净数据（无人设/无小说对话/不砍短答）→ 四套评测
# 2026-11-22 15:2x 修正：改用 **打包(packing)**。原口径下 4,831 步只覆盖 13% 的数据，
# 因为答案中位只有 149 字（≈140 token），而 seq=1024、batch=8 → 86% 是 pad。
# 打包后步数口径：1 遍 = 总token / (batch×seq) ≈ 4,000 步（原来要 ~29,000 步）。
set -u
LOG=/root/_v810.log
PY=/root/miniconda3/bin/python
D=/root/autodl-tmp/ckpt1p5
E=/root/autodl-tmp/eval
DATA=/root/autodl-tmp/sft/v8_10.jsonl
BASE="$D/base80p.pt"
CK="$D/sft_v810.pt"
EPOCHS="${EPOCHS:-1}"

exec >> "$LOG" 2>&1
cd /root/repo || exit 1
echo "[$(date '+%F %T')] ==== v8.10（打包版 · ${EPOCHS} 遍）===="
echo "[$(date '+%F %T')] 基座 $BASE · 数据 $DATA"
ls -lh "$BASE" "$DATA"

STEPS=$($PY - <<PY
import json
toks = 0
for line in open('$DATA', encoding='utf-8'):
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    toks += (len(str(r.get('prompt') or '')) + len(str(r.get('answer') or ''))) / 1.6
print(int(toks * $EPOCHS / (8 * 1024)))
PY
)
echo "[$(date '+%F %T')] 1 遍 token 估算 + 打包步数 = $STEPS"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps "$STEPS" --pack 1 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 \
  --save-every 0 --log-every 100
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 说话 37（第一优先）"
$PY /root/_chat_eval_run.py --ckpt "$CK" --name v810 --out "$E/chat37_v810.json"
echo "[$(date '+%F %T')] 书信 30"
$PY ops/eval/_eval_letter30.py --ckpt "$CK" --name v810 --out "$E/letter30_v810.json"
echo "[$(date '+%F %T')] 旧 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out "$E/v810_610.json"
echo "[$(date '+%F %T')] 新 1,009"
$PY ops/eval/_eval_twoversion.py --ckpt "$CK" --name v810 --vols common,industrial,cross \
  --template raw --out "$E/v810_1009.json"

touch /root/_v810.done
echo "[$(date '+%F %T')] ==== v8.10 全部完成 ===="
