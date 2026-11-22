#!/bin/bash
# v8.5 × 60% 基座（2026-11-22）：v8.4 + PII 掩码 + 2,400 条「别乱给联系方式」反例
set -u
LOG=/root/_v85_60p.log
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt1p5/base_60p.pt
DATA=/root/autodl-tmp/sft/v8_5.jsonl
CK=/root/autodl-tmp/ckpt1p5/sft_v85_on60p.pt

exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 等 v8.4×60% 收尾（含旧 610 + 英文150）"
for i in $(seq 1 300); do
  [ -f /root/_v84_60p.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] v8.4 done 标记：$(ls /root/_v84_60p.done 2>/dev/null || echo 无)"
df -h /root/autodl-tmp | tail -1

cd /root/repo
echo "[$(date '+%F %T')] 开训 v8.5（282,400 条 · 4,900 步 · lr2.5e-6）"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps 4900 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 --save-every 0
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 旧 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out /root/autodl-tmp/eval/v85_60p_610.json
echo "[$(date '+%F %T')] 英文150"
$PY ops/eval/_eval_en.py --ckpt "$CK" --out /root/autodl-tmp/eval/v85_60p_en150.json
echo "[$(date '+%F %T')] 新 1,009"
$PY ops/eval/_eval_twoversion.py --ckpt "$CK" --name v85_on60p \
  --vols common,industrial,cross --template raw \
  --out /root/autodl-tmp/eval/v85_60p_1009.json
echo "[$(date '+%F %T')] 1009 rc=$?"

touch /root/_v85_60p.done
echo "[$(date '+%F %T')] 全部完成"
