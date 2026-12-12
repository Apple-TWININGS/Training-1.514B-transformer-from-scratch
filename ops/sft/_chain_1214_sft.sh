#!/bin/bash
# 12/14 正式 SFT 链（019 上跑；数据与评测集都在 019）
#
# 前置：
#   1) 002 已完成 CPT（/root/autodl-tmp/ckpt_post/oss_final_cptA.pt 或 cptB）
#   2) 该文件已拷到 019：/root/autodl-tmp/ckpt_final_cpt.pt
#   3) 019 上存在 /root/autodl-tmp/sft/mix_v5.jsonl（或用 --sft 指定）
#
# 用法：
#   nohup setsid bash ops/sft/_chain_1214_sft.sh > /root/_chain1214.log 2>&1 &
#
# 流程：事实清洗 → 抽检闸门（>15% 停）→ SFT 1500 步 → 610 → K12 → 事实闸
set -u
cd /root/repo
PY=/root/miniconda3-py311/bin/python3.14
SFT=${SFT:-/root/autodl-tmp/sft/mix_v5.jsonl}
CLEAN=${CLEAN:-/root/autodl-tmp/sft/mix_v5.factclean.jsonl}
BASE=${BASE:-/root/autodl-tmp/ckpt_final_cpt.pt}
OUT=${OUT:-/root/autodl-tmp/ckpt_sft_1214.pt}
LOG=/root/_chain1214.log

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "step1: fact filter ($SFT -> $CLEAN)"
$PY ops/sft/_filter_sft_facts.py --sft "$SFT" --out "$CLEAN" \
    --report /root/_fact_filter_1214.json --batch 10 --workers 4 || { log "filter failed"; exit 1; }

log "step2: pre-train audit gate (max 15%)"
$PY ops/sft/_audit_sft_facts.py --sft "$CLEAN" --n 120 --tags knowledge,know,wikidata,k12 \
    --max-rate 0.15 --out /root/_audit_1214.json || { log "AUDIT GATE FAILED — 禁止训练"; exit 2; }

log "step3: SFT 1500 steps on $BASE"
setsid nohup env PYTHONPATH=/root/repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$CLEAN" --out "$OUT" \
  --steps 1500 --batch 4 --seq 2048 --lr 1e-6 --warmup 100 --log-every 100 \
  --mix '{"long_answer":1.5,"domain_oss":1.5,"english_clean":1.5,"translation_clean":1.2,"safety_reason":2.0,"tool_aligned":1.5,"code_func":1.5,"code_exec":1.5,"code":1.5,"code_output":1.5,"code_complete":1.5,"benign":1.5,"tool_step":1.2,"default":1.0}' \
  > /root/_sft_1214.log 2>&1 < /dev/null &
while true; do sz=$(stat -c%s "$OUT" 2>/dev/null || echo 0); [ "$sz" -gt 6000000000 ] && break; sleep 60; done
sleep 20

log "step4: 610 + K12 + fact gate"
$PY -u ops/eval/_board610_run.py --ckpt "$OUT" --out /root/autodl-tmp/eval/board/sft1214_610.jsonl > /root/_eval610_1214.log 2>&1
$PY -u ops/bench/_eval_k12_200.py "$OUT" /root/autodl-tmp/eval/board/sft1214_k12.json > /root/_eval_k12_1214.log 2>&1
$PY ops/bench/_judge610_factcheck.py --answers "/root/autodl-tmp/eval/board/sft1214_610.jsonl:sft1214" \
    --dims knowledge,domain --out /root/_fact_1214.json --batch 10 --workers 6 > /root/_fact_1214.log 2>&1
log "ALL DONE"
cat /root/_fact_1214.log | tail -2 >> "$LOG"
