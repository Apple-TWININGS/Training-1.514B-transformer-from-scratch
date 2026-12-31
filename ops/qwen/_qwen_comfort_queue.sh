#!/bin/bash
# Qwen2.5-1.5B comfort project: 5 LoRA experts + shared base (2026-12-30).
# Waits for the already-running e2 training, then generates the e2 stories and
# trains e3, e1, e4, e5 in sequence.  Logs under /root/_dl/qwen_*.log.
set -u
LOG=/root/_dl/qwen_comfort_queue.log
exec >> "$LOG" 2>&1
echo "=== Qwen comfort queue start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
BASE=/root/autodl-tmp/models/qwen25-1.5b-instruct-ms/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master
DATA=/root/autodl-tmp/qwen_comfort/data
AD=/root/autodl-tmp/qwen_comfort/adapters
EV=/root/autodl-tmp/qwen_comfort/eval
mkdir -p "$AD" "$EV"

# ---- wait for e2 training (started manually at 20:41) ----
while pgrep -f 'ops/qwen/_train_qwen_lora.py.*e2_chenshen' > /dev/null; do sleep 20; done
echo "[$(date '+%T')] e2 training process gone"
cat "$AD/e2_chenshen/train.summary.json" 2>/dev/null || echo "WARN: no e2 summary"
if [ -f "$AD/e2_chenshen/adapter_model.safetensors" ]; then
  "$PY" -u ops/qwen/_gen_qwen.py --base "$BASE" --adapter "$AD/e2_chenshen" --arm e2 \
    --out "$EV/qwen_e2_10stories.jsonl" --max-new 1400 > /root/_dl/qwen_e2_gen.log 2>&1
  echo "[$(date '+%T')] e2 gen rc=$?"
else
  echo "[$(date '+%T')] e2 adapter missing, skip e2 gen"
fi

# ---- e3: AI->human comedy ----
"$PY" -u ops/qwen/_train_qwen_lora.py --base "$BASE" --data "$DATA/qwen_e3_ai_human_comedy.jsonl" \
  --out "$AD/e3_ai_human_comedy" --epochs 4 --max-seq 1280 --batch 6 --lr 1e-4 --lora-r 16 --lora-alpha 32 \
  > /root/_dl/qwen_e3_train.log 2>&1
echo "[$(date '+%T')] e3 train rc=$?"
if [ -f "$AD/e3_ai_human_comedy/adapter_model.safetensors" ]; then
  "$PY" -u ops/qwen/_gen_qwen.py --base "$BASE" --adapter "$AD/e3_ai_human_comedy" --arm e3 \
    --out "$EV/qwen_e3_10stories.jsonl" --max-new 1400 > /root/_dl/qwen_e3_gen.log 2>&1
  echo "[$(date '+%T')] e3 gen rc=$?"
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

echo "QWEN_COMFORT_5LORA_DONE $(date '+%F %T')"
