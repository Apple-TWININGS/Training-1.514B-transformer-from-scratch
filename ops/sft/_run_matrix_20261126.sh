#!/bin/bash
# 100% 基座 SFT 交付矩阵（合并版：4 波 × 2 版 = 8 臂，002 双卡各跑一版）
#
# 数据：
#   DATA2 = delivery2（98,696 行）                  —— 基线 + 槽位修复
#   DATA3 = delivery3（105,599 行）                 —— +领域 2,903 / 工具 2,000 / 翻译 2,000
#   DATA4 = delivery5（121,099 行）                 —— +安全 3,000 / 逻辑 CoT 2,000 / 通识 6,000 / 抗幻觉 4,500
#
# 用法（002）：
#   bash ops/sft/_run_matrix_20261126.sh /root/autodl-tmp/ckpt_31b_v2/latest.pt
#
# 每版约 2.3h（单卡 ~6.1k token/s），4 波 ≈ 9.2h。
set -u
BASE="${1:-/root/autodl-tmp/ckpt_31b_v2/latest.pt}"
DATA2=/root/autodl-tmp/delivery2.jsonl
DATA3=/root/autodl-tmp/delivery3.jsonl
DATA4=/root/autodl-tmp/delivery5.jsonl
OUT=/root/autodl-tmp/ckpt_100p
PY=/root/miniconda3/bin/python
MIX='{"empathy*":2.5,"crisis":2.0,"persona":2.0,"chat_multi*":1.5,"letter*":1.2,"identity*":1.5,"errbook":2.0,"halluc*":3.0,"honest*":3.0,"tool_call":1.0,"code*":0.6,"know":0.6,"knowledge":0.6,"cot*":0.6,"biz":0.6,"k12":0.8,"translation":1.0,"default":1.0}'
MIX_STRONG='{"empathy*":3.5,"crisis":2.5,"persona":2.5,"chat_multi*":2.0,"letter*":1.5,"tool_call":1.0,"code*":0.5,"know":0.5,"cot*":0.5,"default":0.7}'
mkdir -p "$OUT" /root/autodl-tmp/eval/board

run_arm() {  # $1=name $2=gpu ...（--data 覆盖数据）
  local name="$1"; shift
  local gpu="$1"; shift
  local data="$DATA2"
  local -a args=()
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --data) data="$2"; shift 2;;
      *) args+=("$1"); shift;;
    esac
  done
  local ck="$OUT/sft_${name}.pt"
  local log="/root/_sft_${name}.log"
  [ -f "/root/_sft_${name}.done" ] && { echo "[$name] 已完成，跳过"; return; }
  local rows steps
  rows=$(wc -l < "$data")
  steps=$($PY -c "import math;print(math.ceil(2*$rows*257/(8*1024)))")
  echo "== [$name] $(date '+%F %T') GPU$gpu data=$(basename "$data") steps=$steps"
  CUDA_VISIBLE_DEVICES=$gpu $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$data" \
    --out "$ck" --steps "$steps" --pack 1 --batch 8 --seq 1024 --save-every 0 --log-every 200 \
    "${args[@]}" > "$log" 2>&1
  echo "[$name] 训练 rc=$?"
  CUDA_VISIBLE_DEVICES=$gpu $PY /root/_chat_eval_run.py --ckpt "$ck" --name "$name" --out "/root/autodl-tmp/eval/chat37_${name}.json" > "/root/_eval_${name}_chat.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu $PY ops/eval/_eval_letter30.py --ckpt "$ck" --name "$name" --out "/root/autodl-tmp/eval/letter30_${name}.json" > "/root/_eval_${name}_letter.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu $PY ops/eval/_board610_run.py --ckpt "$ck" --out "/root/autodl-tmp/eval/board/sft_${name}_610.jsonl" > "/root/_eval_${name}_610.log" 2>&1
  $PY ops/eval/_board610_score.py --answers "/root/autodl-tmp/eval/board/sft_${name}_610.jsonl" --name "$name" > "/root/autodl-tmp/eval/board/sft_${name}_610_score.json" 2>/dev/null || true
  CUDA_VISIBLE_DEVICES=$gpu $PY ops/eval/_eval_en.py --ckpt "$ck" --out "/root/autodl-tmp/eval/en150_${name}.json" > "/root/_eval_${name}_en.log" 2>&1
  touch "/root/_sft_${name}.done"
  echo "[$name] 完成 $(date '+%F %T')"
}

echo "===================== SFT 矩阵 $(date '+%F %T') base=$BASE ====================="

# 第 1 波：delivery2 基线（加权 vs 不加权对照）
run_arm d1 0 --lr 2.5e-6 --warmup 100 --mix "$MIX" &
run_arm d2 1 --lr 2.5e-6 --warmup 100 &
wait

# 第 2 波：delivery3（+领域/工具/翻译）
if [ -f "$DATA3" ]; then
  run_arm d3 0 --data "$DATA3" --lr 2.5e-6 --warmup 100 --mix "$MIX" &
  run_arm d4 1 --data "$DATA3" --lr 2.5e-6 --warmup 100 &
  wait
fi

# 第 3 波：delivery5（+安全/逻辑 CoT/通识/抗幻觉 4.5k；幻觉维 1/14 是最大漏项）
if [ -f "$DATA4" ]; then
  run_arm d5 0 --data "$DATA4" --lr 2.5e-6 --warmup 100 --mix "$MIX" &
  run_arm d6 1 --data "$DATA4" --lr 2.5e-6 --warmup 100 &
  wait
fi

# 第 4 波（d7/d8）**不自动跑**：等 3 波结果汇总、看完单科分再决定（见 _run_wave4_20261126.sh）
echo "===================== 3 波完成，汇总 $(date '+%F %T') ====================="
$PY /root/_summarize_waves.py 2>&1 | tail -30
touch /root/_sft_wave3.done
echo "===================== SFT 矩阵完成 $(date '+%F %T') ====================="
ls -lh "$OUT"/*.pt 2>/dev/null | tail -10
