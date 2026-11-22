#!/bin/bash
# v8.16c：清洗过的数据（去掉 167 条"对负面情绪笑"+ 收敛 2,819 条多余哈哈 + 补 40 条安慰）
set -u
LOG=/root/_v816c.log
PY=/root/miniconda3/bin/python
D=/root/autodl-tmp/ckpt1p5
E=/root/autodl-tmp/eval
BASE="$D/base83.3p.pt"
DATA=/root/autodl-tmp/sft/v8_16c.jsonl
CK="$D/sft_v816.pt"
EPOCHS=2

exec >> "$LOG" 2>&1
cd /root/repo || exit 1
echo "===================== v8.16c [$(date '+%F %T')] ====================="
ls -lh "$BASE" "$DATA" || { echo "缺基座或数据"; exit 1; }

STEPS=$($PY /root/_steps_v814.py "$DATA" "$EPOCHS")
echo "[$(date '+%F %T')] 数据 $(wc -l < "$DATA") 条 · 步数 $STEPS（$EPOCHS 遍）"
rm -f "$CK"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps "$STEPS" --pack 1 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 \
  --save-every 0 --log-every 200
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 说话 37"
$PY /root/_chat_eval_run.py --ckpt "$CK" --name v816 --out "$E/chat37_v816.json"
echo "[$(date '+%F %T')] 书信 30"
$PY ops/eval/_eval_letter30.py --ckpt "$CK" --name v816 --out "$E/letter30_v816.json"
echo "[$(date '+%F %T')] 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out "$E/v816_610.json"
touch /root/_v816.done
echo "[$(date '+%F %T')] ==== v8.16c 全部完成 ===="
