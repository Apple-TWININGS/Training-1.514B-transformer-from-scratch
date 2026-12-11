#!/bin/bash
# 知识 CPT pilot 启动器（task-3，A' 方案）
#
# ⚠️ 分支声明：③（0.8B 知识 CPT）从 **step 220,250 的退火基座**起跑，**不继承 pilot 结束后的权重**。
#    pilot 与 ③ 是两条独立分支。本脚本的输出只写 `/root/autodl-tmp/ckpt_know_pilot$ARM`，
#    **绝不回写 `/root/autodl-tmp/ckpt_v7_full/latest.pt`**（base 目录只读）。
#
# 配方与 lead 定的 ③ 一致（1,525 步 = 299.8M token，是 ③ 800M 的 37.5%）：
#   · ckpt 保留绝对 step=220,250（EXPECT_STEP0=220250 硬断言；所以 --tokens 43.6027392e9
#     → total_steps=221,775 → 1,525 步）
#   · lr 2e-5，warmup 200，RELWARM=1（5e-6 → 2e-5，接上①段终值）
#   · --stages 0.0,0.99931 → decay 从 step 221,622 起，最后 153 步线性到 5% 地板 = 1e-6
#   · 自检：step 220,251 lr≈5.0e-6；step 220,451 lr≈2.0e-5；末步 221,775 lr≈1e-6
#
# 用法:
#   bash ops/train/_launch_know_pilot.sh init|smoke|train|all  A|B
#
# 硬约束：
#   · 只读 base，绝不写 ckpt_v7_full；
#   · 起训练前检查 GPU 空闲（有训练在跑就退出，绝不让两个训练抢卡）；
#   · 训练器必须是带 RELWARM + EXPECT_STEP0 的共享版，否则拒绝启动。
set -euo pipefail

MODE=${1:?init|smoke|train|all}
ARM=${2:?A|B}
BASE=/root/autodl-tmp/ckpt_v7_full/latest.pt
REPO=/root/repo
TRAINER=$REPO/ops/train/_train_1b_v2_smoke.py
case "$ARM" in
  A) CASE=/root/autodl-tmp/corpus-knowledge-cpt/pilotA
     OUT=/root/autodl-tmp/ckpt_know_pilotA; LOG=/root/_know_pilotA.log; PORT=29640 ;;
  B) CASE=/root/autodl-tmp/corpus-knowledge-cpt/pilotB
     OUT=/root/autodl-tmp/ckpt_know_pilotB; LOG=/root/_know_pilotB.log; PORT=29642 ;;
  *) echo "bad arm: $ARM"; exit 2 ;;
esac

gpu_busy() {
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -n | tail -1)
  [ "$used" -gt 5000 ]
}

check_trainer() {
  if ! grep -q "RELWARM" "$TRAINER" || ! grep -q "EXPECT_STEP0" "$TRAINER"; then
    echo "!! 共享训练器缺 RELWARM/EXPECT_STEP0 补丁，拒绝启动"; exit 4
  fi
  echo "== 训练器: $TRAINER（RELWARM $(grep -c RELWARM "$TRAINER") 处 / EXPECT_STEP0 $(grep -c EXPECT_STEP0 "$TRAINER") 处）"
}

do_init() {
  cd "$REPO"
  /root/miniconda3/bin/python ops/train/_make_pilot_init.py --base "$BASE" --out "$OUT/latest.pt"
}

do_train() {
  check_trainer
  if gpu_busy; then
    echo "!! GPU 忙（有别的训练在跑），拒绝启动 pilot"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
    exit 3
  fi
  cd "$REPO"
  echo "== 启动 pilot$ARM · corpus=$CASE · out=$OUT · log=$LOG"
  env TRAIN_COMPILE=1 SAMPLER_FF=0 SAMPLER_SELFTEST=1 V2_CORP="$CASE" \
      RELWARM=1 WARM_STEP0=220251 WARM_FLOOR=0.25 EXPECT_STEP0=220250 \
      NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PREFETCH_DEPTH=16 \
      /root/miniconda3/bin/torchrun --nproc_per_node=2 --master_port="$PORT" \
      "$TRAINER" --config config-1_5b.yaml \
      --micro 3 --seq 4096 --accum 8 --out "$OUT" \
      --tokens 43.6027392e9 --stages 0.0,0.99931 --mix '{}' \
      --lr 2e-5 --warmup 200 --save-every 250 --log-every 10 && echo "== pilot$ARM 训练结束"
}

do_smoke() {
  check_trainer
  local SOUT=/root/autodl-tmp/ckpt_know_smoke_$ARM
  if gpu_busy; then echo "!! GPU 忙，拒绝冒烟"; exit 3; fi
  mkdir -p "$SOUT"
  [ -f "$SOUT/latest.pt" ] || ln "$OUT/latest.pt" "$SOUT/latest.pt"
  cd "$REPO"
  env TRAIN_COMPILE=1 SAMPLER_FF=0 SAMPLER_SELFTEST=1 V2_CORP="$CASE" \
      RELWARM=1 WARM_STEP0=220251 WARM_FLOOR=0.25 EXPECT_STEP0=220250 \
      NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PREFETCH_DEPTH=16 \
      /root/miniconda3/bin/torchrun --nproc_per_node=2 --master_port=$((PORT+1)) \
      "$TRAINER" --config config-1_5b.yaml \
      --micro 3 --seq 4096 --accum 8 --out "$SOUT" \
      --tokens 43.6027392e9 --stages 0.0,0.99931 --mix '{}' \
      --lr 2e-5 --warmup 200 --smoke 30 --save-every 250 --log-every 5
  echo "== smoke 完成（$SOUT 可删）"
}

case "$MODE" in
  init)  do_init ;;
  train) do_train ;;
  all)   do_init; do_train ;;
  smoke) do_smoke ;;
  *) echo "bad mode: $MODE"; exit 2 ;;
esac
