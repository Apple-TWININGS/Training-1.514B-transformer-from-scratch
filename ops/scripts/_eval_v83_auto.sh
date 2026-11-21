#!/bin/bash
# 2026-11-22：等 v8.3 SFT 收尾 → 自动串行出四份结果
#   ① v8.3 610  ② v8.3 英文150  ③ v4plus 610  ④ 基座 vs v8.3 口语 A/B
# 产物：/root/autodl-tmp/eval/*.json + /root/_eval_v83_auto.log；完成时写 /root/_eval_v83_auto.done
set -u
PY=/root/miniconda3/bin/python
LOG=/root/_eval_v83_auto.log
CK=/root/autodl-tmp/ckpt1p5/sft_v83.pt
DONE=/root/_eval_v83_auto.done
rm -f "$DONE"
echo "[$(date '+%F %T')] 守护启动：等 $CK（训练进程退出后才算）" >> "$LOG"

miss=0
for i in $(seq 1 400); do
  if [ -f "$CK" ] && ! pgrep -f "[s]ft_from_ckpt_051.py" >/dev/null; then
    break
  fi
  if ! pgrep -f "[s]ft_from_ckpt_051.py" >/dev/null; then
    miss=$((miss+1))
    if [ "$miss" -ge 3 ]; then
      echo "[$(date '+%F %T')] 训练进程已退但没 $CK（可能中途挂了），放弃评测" >> "$LOG"
      exit 1
    fi
  else
    miss=0
  fi
  sleep 60
done
if [ ! -f "$CK" ]; then
  echo "[$(date '+%F %T')] 等待超时，放弃" >> "$LOG"
  exit 1
fi
sleep 90   # 等显存释放
cd /root/repo || exit 1
du -sh "$CK" >> "$LOG" 2>&1

echo "[$(date '+%F %T')] ① v8.3 610 题" >> "$LOG"
$PY ops/eval/_eval610.py --ckpt "$CK" --out /root/autodl-tmp/eval/v83_610.json >> "$LOG" 2>&1
echo "[$(date '+%F %T')] ① 结束 rc=$?" >> "$LOG"

echo "[$(date '+%F %T')] ② v8.3 英文 150" >> "$LOG"
$PY ops/eval/_eval_en.py --ckpt "$CK" --out /root/autodl-tmp/eval/v83_en150.json >> "$LOG" 2>&1
echo "[$(date '+%F %T')] ② 结束 rc=$?" >> "$LOG"

echo "[$(date '+%F %T')] ③ v4plus 610 题" >> "$LOG"
$PY ops/eval/_eval610.py --ckpt /root/autodl-tmp/ckpt1p5/sft_v4plus.pt \
    --out /root/autodl-tmp/eval/v4plus_610.json >> "$LOG" 2>&1
echo "[$(date '+%F %T')] ③ 结束 rc=$?" >> "$LOG"

echo "[$(date '+%F %T')] ④ 基座 vs v8.3 口语 A/B" >> "$LOG"
$PY /root/_chitchat_ab.py --ckpts base=/root/autodl-tmp/ckpt1p5/base_latest.pt \
    v83="$CK" --out /root/autodl-tmp/eval/chat_ab_021.json >> "$LOG" 2>&1
echo "[$(date '+%F %T')] ④ 结束 rc=$?" >> "$LOG"

touch "$DONE"
echo "[$(date '+%F %T')] 全部完成" >> "$LOG"
