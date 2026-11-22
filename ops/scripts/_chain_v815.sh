#!/bin/bash
# v8.15：会说话 + 常识实体版。等 v8.14 训完 → 2 遍 → 四套评测
set -u
LOG=/root/_v815.log
PY=/root/miniconda3/bin/python
D=/root/autodl-tmp/ckpt1p5
E=/root/autodl-tmp/eval
DATA=/root/autodl-tmp/sft/v8_15.jsonl
BASE="$D/base80p.pt"
CK="$D/sft_v815.pt"
EPOCHS=2

exec >> "$LOG" 2>&1
cd /root/repo || exit 1
echo "===================== v8.15 [$(date '+%F %T')] ====================="
for i in $(seq 1 400); do
  [ -f /root/_v814.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] v8.14 done? $(ls /root/_v814.done 2>/dev/null || echo 超时)"
echo "[$(date '+%F %T')] v8.14 结果："
cat "$E/v814_610.json" 2>/dev/null | tail -20
cat "$E/letter30_v814.json" 2>/dev/null | tail -3

if [ ! -f "$DATA" ]; then
  echo "缺 v8_15.jsonl，先建"
  $PY -u ops/sft/_build_v8_15.py
fi
STEPS=$($PY /root/_steps_v814.py "$DATA" "$EPOCHS")
echo "[$(date '+%F %T')] 打包步数 $STEPS（$EPOCHS 遍）"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps "$STEPS" --pack 1 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 \
  --save-every 0 --log-every 100
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 说话 37"
$PY ops/eval/_chat_eval_run.py --ckpt "$CK" --name v815 --out "$E/chat37_v815.json"
echo "[$(date '+%F %T')] 书信 30"
$PY ops/eval/_eval_letter30.py --ckpt "$CK" --name v815 --out "$E/letter30_v815.json"
echo "[$(date '+%F %T')] 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out "$E/v815_610.json"
touch /root/_v815.done
echo "[$(date '+%F %T')] ==== v8.15 全部完成 ===="
