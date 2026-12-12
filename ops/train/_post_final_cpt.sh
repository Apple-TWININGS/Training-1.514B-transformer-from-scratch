#!/bin/bash
# 终态基座后的两段 0.5B 代码 CPT（2026-12-12 定稿）
#
# 用法（在 002 上）：
#   nohup setsid bash ops/train/_post_final_cpt.sh > /root/_post_final.log 2>&1 &
#
# 前置：A 退火跑到 step 233,078（45.825B token）并在 /root/autodl-tmp/ckpt_a3/latest.pt 落盘。
# 产物：
#   /root/autodl-tmp/ckpt_post/_base_final.pt   （冻结的终态基座）
#   /root/autodl-tmp/ckpt_post/oss_final_cptA.pt（方案 A：codetool 配比 0.5B，lr 1e-5）
#   /root/autodl-tmp/ckpt_post/oss_final_cptB.pt（方案 B：replay 65% + 代码 35%，lr 5e-6）
#
# SFT 与 610 评测在 019 上做（数据与评测集都在那边），本脚本只负责 CPT。

set -u
ROOT=/root/autodl-tmp
OUT=$ROOT/ckpt_post
PY=/root/miniconda3/bin/python
TRAIN="$PY -m torch.distributed.run --nproc_per_node=2 --master_port=29666 ops/train/_train_1b_v2_smoke.py"
mkdir -p "$OUT"

log() { echo "[$(date '+%F %T')] $*"; }

# ---------- 0. 等终态并冻结基座 ----------
log "waiting for step 233,078 ..."
while true; do
  step=$($PY - <<'PY'
import torch
try:
    d = torch.load("/root/autodl-tmp/ckpt_a3/latest.pt", map_location="cpu", mmap=True, weights_only=False)
    print(d.get("step", 0))
except Exception:
    print(0)
PY
)
  if [ "${step:-0}" -ge 233078 ]; then break; fi
  sleep 300
done
log "final base at step $step, freezing"
cp "$ROOT/ckpt_a3/latest.pt" "$OUT/_base_final.pt"
md5sum "$OUT/_base_final.pt" > "$OUT/_base_final.md5"
log "frozen: $(cat "$OUT/_base_final.md5")"

# ---------- A. codetool 配比复刻（0.5B, lr 1e-5） ----------
cd /root/repo
log "CPT-A start (0.5B, codetool-clean mix, lr 1e-5)"
V2_CORP=$ROOT/corpus-codetool-clean $TRAIN \
  --config config-1_5b.yaml --micro 3 --seq 4096 --accum 8 \
  --init "$OUT/_base_final.pt" \
  --out "$OUT/cptA_work" \
  --tokens 0.5e9 --stages 0.0,0.0 --lr 1e-5 \
  --save-every 250 --log-every 10 \
  > "$OUT/cptA.log" 2>&1
cp "$OUT/cptA_work/latest.pt" "$OUT/oss_final_cptA.pt" 2>/dev/null && \
  md5sum "$OUT/oss_final_cptA.pt" > "$OUT/oss_final_cptA.md5"
log "CPT-A done: $(cat "$OUT/oss_final_cptA.md5" 2>/dev/null)"

# ---------- B. 保守配比（0.5B, lr 5e-6, 代码 35% + replay 65%） ----------
log "CPT-B start (0.5B, anneal mix with code boost, lr 5e-6)"
V2_CORP=$ROOT/corpus-v2-full-v8ianneal-fixed2 $TRAIN \
  --config config-1_5b.yaml --micro 3 --seq 4096 --accum 8 \
  --init "$OUT/_base_final.pt" \
  --out "$OUT/cptB_work" \
  --tokens 0.5e9 --stages 0.0,0.0 --lr 5e-6 \
  --mix '{"replay_code":3.0,"new_foreign_code":2.5,"code_pairs":2.0,"extra_multilang_code":2.0,"default":1.0}' \
  --save-every 250 --log-every 10 \
  > "$OUT/cptB.log" 2>&1
cp "$OUT/cptB_work/latest.pt" "$OUT/oss_final_cptB.pt" 2>/dev/null && \
  md5sum "$OUT/oss_final_cptB.pt" > "$OUT/oss_final_cptB.md5"
log "CPT-B done: $(cat "$OUT/oss_final_cptB.md5" 2>/dev/null)"
log "ALL DONE"
