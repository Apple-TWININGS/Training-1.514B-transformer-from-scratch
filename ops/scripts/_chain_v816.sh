#!/bin/bash
# v8.16：新基座（002 最新）+ 四条件配方 + 补课块。等 v8.15 完 → 2 遍 → 评测
set -u
LOG=/root/_v816.log
PY=/root/miniconda3/bin/python
D=/root/autodl-tmp/ckpt1p5
E=/root/autodl-tmp/eval
DATA=/root/autodl-tmp/sft/v8_16.jsonl
CK="$D/sft_v816.pt"
EPOCHS=2

exec >> "$LOG" 2>&1
cd /root/repo || exit 1
echo "===================== v8.16 [$(date '+%F %T')] ====================="

# 等 v8.15 结束
for i in $(seq 1 400); do
  [ -f /root/_v815.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] v8.15 done? $(ls /root/_v815.done 2>/dev/null || echo 超时)"
cat "$E/v815_610.json" 2>/dev/null | tail -12

# 等新基座落地（002 → 021 传输）
BASE=""
for i in $(seq 1 120); do
  B=$(ls -S "$D"/base8*.pt 2>/dev/null | head -1)
  if [ -n "${B:-}" ] && [ "$B" != "$D/base80p.pt" ] && [ "$B" != "$D/base82p.pt" ]; then
    # 等文件不再增长
    s1=$(stat -c %s "$B"); sleep 20; s2=$(stat -c %s "$B")
    if [ "$s1" = "$s2" ] && [ "$s1" -gt 15000000000 ]; then BASE="$B"; break; fi
  fi
  sleep 30
done
[ -z "$BASE" ] && { BASE="$D/base80p.pt"; echo "  ⚠ 没等到新基座，退回 base80p"; }
echo "[$(date '+%F %T')] init = $BASE"

ls -lh "$DATA" || { echo "缺 v8_16.jsonl，先建"; $PY -u ops/sft/_build_v8_16.py; }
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
