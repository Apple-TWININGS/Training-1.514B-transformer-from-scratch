#!/bin/bash
# v8.6 × 60% 基座（2026-11-22）：**去掉全部 OSS/公司业务语料**，只留通用能力 + 口语 + 文书
# 业务知识改由网页端 RAG（17,000+ 条）承担，不再往权重里灌。
set -u
LOG=/root/_v86_60p.log
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/ckpt1p5/base_60p.pt
DATA=/root/autodl-tmp/sft/v8_6.jsonl
CK=/root/autodl-tmp/ckpt1p5/sft_v86_on60p.pt

exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] 开训 v8.6（252,311 条 · 4,783 步 · lr2.5e-6 · 无 OSS 业务语料）"
df -h /root/autodl-tmp | tail -1

cd /root/repo
$PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$DATA" --out "$CK" \
  --steps 4783 --batch 8 --seq 1024 --lr 2.5e-6 --warmup 100 --save-every 0
echo "[$(date '+%F %T')] 训练 rc=$?"

echo "[$(date '+%F %T')] 旧 610"
$PY ops/eval/_eval610.py --ckpt "$CK" --out /root/autodl-tmp/eval/v86_60p_610.json
echo "[$(date '+%F %T')] 新 1,009"
$PY ops/eval/_eval_twoversion.py --ckpt "$CK" --name v86_on60p \
  --vols common,industrial,cross --template raw --out /root/autodl-tmp/eval/v86_60p_1009.json
echo "[$(date '+%F %T')] 书信 30 题"
$PY ops/eval/_eval_letter30.py --ckpt "$CK" --name v86_on60p \
  --out /root/autodl-tmp/eval/letter30_v86.json
echo "[$(date '+%F %T')] 说话 37 题"
$PY /root/_chat_eval_run.py --ckpt "$CK" --name v86_on60p --out /root/autodl-tmp/eval/chat37_v86.json

touch /root/_v86_60p.done
echo "[$(date '+%F %T')] 全部完成"
