#!/bin/bash
# v8.16：新基座 base83.3p.pt（002 step 152,500 = 83.3%）+ 四条件配方 + 补课块。2 遍。
set -u
LOG=/root/_v816.log
PY=/root/miniconda3/bin/python
D=/root/autodl-tmp/ckpt1p5
E=/root/autodl-tmp/eval
BASE="$D/base83.3p.pt"
DATA=/root/autodl-tmp/sft/v8_16.jsonl
CK="$D/sft_v816.pt"
EPOCHS=2

exec >> "$LOG" 2>&1
cd /root/repo || exit 1
echo "===================== v8.16 [$(date '+%F %T')] init=$BASE ====================="
ls -lh "$BASE" "$DATA" || { echo "缺基座或数据，退出"; exit 1; }

STEPS=$($PY /root/_steps_v814.py "$DATA" "$EPOCHS")
echo "[$(date '+%F %T')] 打包步数 $STEPS（$EPOCHS 遍）"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps "$STEPS" --pack 1 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 \
  --save-every 0 --log-every 100
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 说话 37"
$PY ops/eval/_chat_eval_run.py --ckpt "$CK" --name v816 --out "$E/chat37_v816.json"
echo "[$(date '+%F %T')] 书信 30"
$PY ops/eval/_eval_letter30.py --ckpt "$CK" --name v816 --out "$E/letter30_v816.json"
echo "[$(date '+%F %T')] 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out "$E/v816_610.json"
touch /root/_v816.done
echo "[$(date '+%F %T')] ==== v8.16 全部完成 ===="
