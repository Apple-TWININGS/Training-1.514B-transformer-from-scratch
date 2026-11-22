#!/bin/bash
# 对照实验（2026-11-22）：v8.3 的同一套数据与配方，换成早期基座（60%），看 610 是否回到 v4 的 209 附近。
# 前置：021 已开机；002 上有 base_60p.pt。
set -u
LOG=/root/_ablation_60p.log
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt1p5/base_60p.pt
CK=/root/autodl-tmp/ckpt1p5/sft_v83_on_60p.pt

exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 对照实验启动"

if [ ! -f "$BASE" ]; then
  echo "[$(date '+%F %T')] 从 002 拉 base_60p.pt（6GB）"
  scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -P 20639 -i /root/_xv root@connect.nma1.seetacloud.com:/root/autodl-tmp/base_60p.pt "$BASE"
  if [ ! -f "$BASE" ]; then
    echo "[$(date '+%F %T')] 拉取失败，终止"
    exit 1
  fi
fi
ls -lh "$BASE"

cd /root/repo
echo "[$(date '+%F %T')] 开训：v8.3 数据 × 60% 基座（40,000 步，与 v8.3 同配方）"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft /root/autodl-tmp/sft/v8_3.jsonl --out "$CK" --steps 40000 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 400 --save-every 0
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out /root/autodl-tmp/eval/v83_60p_610.json
echo "[$(date '+%F %T')] 英文150"
$PY ops/eval/_eval_en.py --ckpt "$CK" --out /root/autodl-tmp/eval/v83_60p_en150.json

touch /root/_ablation_done.flag
echo "[$(date '+%F %T')] 全部完成"
