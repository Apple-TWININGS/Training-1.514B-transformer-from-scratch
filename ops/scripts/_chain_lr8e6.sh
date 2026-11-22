#!/bin/bash
# lr 探针（2026-11-22，等对照实验跑完再起）：78% 基座 × v8.3 数据 × **lr 8e-6**（v8.3 用的是 2.5e-6）
#
# 要验的假设（老 Agent）：78% 基座分布更尖，同样的 lr 只挪动一点点 → SFT 学不到格式。
# 判据：若 610 明显回升（≥200），说明「按基座成熟度调 lr」能救；若仍 ~187，说明不是 lr 的事。
set -u
LOG=/root/_lr8e6.log
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt1p5/base_latest.pt     # 78%
CK=/root/autodl-tmp/ckpt1p5/sft_v83_lr8e6.pt

exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] lr 探针启动：等对照实验 done 标记"
for i in $(seq 1 600); do
  [ -f /root/_ablation_done.flag ] && break
  sleep 60
done
echo "[$(date '+%F %T')] 对照实验状态：$(ls /root/_ablation_done.flag 2>/dev/null || echo 未完成)"

if [ ! -f "$BASE" ]; then
  echo "[$(date '+%F %T')] ❌ 缺 $BASE，终止"; exit 1
fi

df -h /root/autodl-tmp | tail -1
cd /root/repo
echo "[$(date '+%F %T')] 开训：78% 基座 × v8.3 数据 × lr 8e-6"
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft /root/autodl-tmp/sft/v8_3.jsonl --out "$CK" --steps 40000 --batch 8 --seq 1024 --lr 8e-6 --warmup 400 --save-every 0
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out /root/autodl-tmp/eval/v83_lr8e6_610.json
echo "[$(date '+%F %T')] 英文150"
$PY ops/eval/_eval_en.py --ckpt "$CK" --out /root/autodl-tmp/eval/v83_lr8e6_en150.json

touch /root/_lr8e6_done.flag
echo "[$(date '+%F %T')] 全部完成"
