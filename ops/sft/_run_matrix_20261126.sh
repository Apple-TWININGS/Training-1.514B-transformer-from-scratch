#!/bin/bash
# 100% 基座 SFT 干净阶梯（2026-11-26）：4 波 × 2 臂 = 8 版，002 双卡各跑一版。
#
# 数据（均已在 002，由 _build_ladder_002.py 生成；清洗规则见 docs/sft/delivery去重审计-20261125.md）：
#   ladder_d2c.jsonl = v2 基线（清洗后）
#   ladder_d3c.jsonl = d2c + 领域 2,903 + 新工具 2,000 + 翻译 2,000 + 书信槽位 1,139
#   ladder_d4c.jsonl = d3c + 安全 3,000 + 逻辑 CoT 2,000 + 通识 6,000
#   ladder_d5c.jsonl = d4c + 抗幻觉 3,000 + 科学机制 1,500
#
# 用法（002）：
#   bash ops/sft/_run_matrix_20261126.sh /root/autodl-tmp/ckpt_31b_v2/latest.pt
#
# 每版 ≈2.3h（单卡 ~6.1k token/s），4 波 ≈ 9.4h；跑完自动汇总并 touch /root/_sft_matrix.done。
set -u
cd "$(dirname "$0")/../.." || exit 2   # 保证相对路径以 repo 根为准
BASE="${1:-/root/autodl-tmp/ckpt_31b_v2/latest.pt}"
OUT=/root/autodl-tmp/ckpt_100p
PY=/root/miniconda3/bin/python
MIX='{"empathy*":2.5,"crisis":2.0,"persona":2.0,"chat_multi*":1.5,"letter*":1.2,"identity*":1.5,"errbook":2.0,"halluc*":3.0,"honest*":3.0,"tool_call":1.0,"code*":0.6,"know":0.6,"knowledge":0.6,"cot*":0.6,"biz":0.6,"k12":0.8,"translation":1.0,"default":1.0}'
mkdir -p "$OUT" /root/autodl-tmp/eval/board

run_arm() {  # $1=name $2=gpu ...（--data 覆盖数据）
  local name="$1"; shift
  local gpu="$1"; shift
  local data="/root/autodl-tmp/ladder_d2c.jsonl"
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
  echo "== [$name] $(date '+%F %T') GPU$gpu data=$(basename "$data") rows=$rows steps=$steps"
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

echo "===================== SFT 干净阶梯 $(date '+%F %T') base=$BASE ====================="

# 波 1：d2c 基线（加权 vs 对照）
run_arm d2c_w 0 --data /root/autodl-tmp/ladder_d2c.jsonl --lr 2.5e-6 --warmup 100 --mix "$MIX" &
run_arm d2c 1 --data /root/autodl-tmp/ladder_d2c.jsonl --lr 2.5e-6 --warmup 100 &
wait

# 波 2：d3c（+领域/新工具/翻译/书信槽位）
run_arm d3c_w 0 --data /root/autodl-tmp/ladder_d3c.jsonl --lr 2.5e-6 --warmup 100 --mix "$MIX" &
run_arm d3c 1 --data /root/autodl-tmp/ladder_d3c.jsonl --lr 2.5e-6 --warmup 100 &
wait

# 波 3：d4c（+安全/逻辑 CoT/通识）
run_arm d4c_w 0 --data /root/autodl-tmp/ladder_d4c.jsonl --lr 2.5e-6 --warmup 100 --mix "$MIX" &
run_arm d4c 1 --data /root/autodl-tmp/ladder_d4c.jsonl --lr 2.5e-6 --warmup 100 &
wait

# 波 4：d5c（+抗幻觉/科学机制）
run_arm d5c_w 0 --data /root/autodl-tmp/ladder_d5c.jsonl --lr 2.5e-6 --warmup 100 --mix "$MIX" &
run_arm d5c 1 --data /root/autodl-tmp/ladder_d5c.jsonl --lr 2.5e-6 --warmup 100 &
wait

echo "===================== 4 波完成，汇总 $(date '+%F %T') ====================="
$PY /root/_summarize_waves.py 2>&1 | tail -30
touch /root/_sft_matrix.done
