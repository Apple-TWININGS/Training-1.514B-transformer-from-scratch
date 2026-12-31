#!/bin/bash
# Qwen comfort v2: retrain e2/e3 on the cleaned data, then finish e1/e4/e5.
# Started manually AFTER the v1 e3 generation finished (v1 queue stopped before e1).
set -u
LOG=/root/_dl/qwen_clean_v2_queue.log
exec >> "$LOG" 2>&1
echo "=== Qwen clean v2 queue start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/models/qwen25-1.5b-instruct-ms/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master
DATA=/root/autodl-tmp/qwen_comfort/data
AD=/root/autodl-tmp/qwen_comfort/adapters
EV=/root/autodl-tmp/qwen_comfort/eval
mkdir -p "$AD" "$EV"

# ---- e2c: 陈深人格 + S16 persona + story, cleaned ----
"$PY" -u ops/qwen/_train_qwen_lora.py --base "$BASE" --data "$DATA/qwen_e2c_chenshen_s16.jsonl" \
  --out "$AD/e2c_chenshen_s16" --epochs 2 --max-seq 4096 --batch 4 --lr 8e-5 --lora-r 16 --lora-alpha 32 \
  > /root/_dl/qwen_e2c_train.log 2>&1
echo "[$(date '+%T')] e2c train rc=$?"
if [ -f "$AD/e2c_chenshen_s16/adapter_model.safetensors" ]; then
  "$PY" -u ops/qwen/_gen_qwen.py --base "$BASE" --adapter "$AD/e2c_chenshen_s16" --arm e2 \
    --out "$EV/qwen_e2c_10stories.jsonl" --max-new 1400 > /root/_dl/qwen_e2c_gen.log 2>&1
  echo "[$(date '+%T')] e2c gen rc=$?"
fi

# ---- e3b: AI->human comedy, cleaned ----
"$PY" -u ops/qwen/_train_qwen_lora.py --base "$BASE" --data "$DATA/qwen_e3b_comedy_clean.jsonl" \
  --out "$AD/e3b_comedy_clean" --epochs 4 --max-seq 1536 --batch 4 --lr 1e-4 --lora-r 16 --lora-alpha 32 \
  > /root/_dl/qwen_e3b_train.log 2>&1
echo "[$(date '+%T')] e3b train rc=$?"
if [ -f "$AD/e3b_comedy_clean/adapter_model.safetensors" ]; then
  "$PY" -u ops/qwen/_gen_qwen.py --base "$BASE" --adapter "$AD/e3b_comedy_clean" --arm e3 \
    --out "$EV/qwen_e3b_10stories.jsonl" --max-new 1400 > /root/_dl/qwen_e3b_gen.log 2>&1
  echo "[$(date '+%T')] e3b gen rc=$?"
fi

# ---- e1: math ----
"$PY" -u ops/qwen/_train_qwen_lora.py --base "$BASE" --data "$DATA/qwen_e1_math.jsonl" \
  --out "$AD/e1_math" --epochs 1 --max-seq 1536 --batch 6 --lr 1e-4 --lora-r 16 --lora-alpha 32 \
  > /root/_dl/qwen_e1_train.log 2>&1
echo "[$(date '+%T')] e1 train rc=$?"

# ---- e4: translation ----
"$PY" -u ops/qwen/_train_qwen_lora.py --base "$BASE" --data "$DATA/qwen_e4_translation.jsonl" \
  --out "$AD/e4_translation" --epochs 1 --max-seq 1024 --batch 16 --lr 1e-4 --lora-r 16 --lora-alpha 32 \
  > /root/_dl/qwen_e4_train.log 2>&1
echo "[$(date '+%T')] e4 train rc=$?"

# ---- e5: code/tool ----
"$PY" -u ops/qwen/_train_qwen_lora.py --base "$BASE" --data "$DATA/qwen_e5_code_tool.jsonl" \
  --out "$AD/e5_code_tool" --epochs 1 --max-seq 2048 --batch 4 --lr 1e-4 --lora-r 16 --lora-alpha 32 \
  > /root/_dl/qwen_e5_train.log 2>&1
echo "[$(date '+%T')] e5 train rc=$?"

echo "QWEN_COMFORT_ALL_DONE $(date '+%F %T')"
