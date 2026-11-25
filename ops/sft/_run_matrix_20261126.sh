#!/bin/bash
# 100% 基座 SFT 交付矩阵：002 双卡，每卡一版并行，2 版一波。
# 数据：/root/autodl-tmp/v11_delivery2.jsonl（98,696 行）
# 用法（在 002 上，管理员不必）：
#   bash ops/sft/_run_matrix_20261126.sh /root/autodl-tmp/ckpt_31b_v2/latest.pt
#
# 产出：/root/autodl-tmp/ckpt_100p/sft_d<N>.pt + eval/*_d<N>.json + /root/_sft_d<N>.done
# 每版约 2.3h（单卡 6.1k tok/s），8 版 = 4 波 ≈ 9h。
set -u
BASE="${1:-/root/autodl-tmp/ckpt_31b_v2/latest.pt}"
DATA=/root/autodl-tmp/v11_delivery2.jsonl
OUT=/root/autodl-tmp/ckpt_100p
PY=/root/miniconda3/bin/python
MIXJSON='{"empathy*":2.5,"crisis":2.0,"persona":2.0,"chat_multi*":1.5,"letter*":1.2,"identity*":1.5,"errbook":2.0,"tool_call":1.0,"code*":0.6,"know":0.6,"knowledge":0.6,"cot*":0.6,"biz":0.6,"k12":0.8,"translation":1.0,"default":1.0}'
#: 平均每行 ~257 token（86,817 行 → 5,453 步实测反推），步数 = ceil(epochs × rows × 257 / (8×1024))
ROWS=$(wc -l < "$DATA")
steps_for() { $PY -c "import math;print(math.ceil(float('$1')*$ROWS*257/(8*1024)))"; }
STEPS=$(steps_for 2)
mkdir -p "$OUT" /root/autodl-tmp/eval/board

run_arm() {  # $1=name $2=args...（可用 --data <path> 覆盖数据）
  local name="$1"; shift
  local gpu="$1"; shift
  local data="$DATA"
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
  echo "== [$name] $(date '+%F %T') GPU$gpu data=$data"
  CUDA_VISIBLE_DEVICES=$gpu $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$data" \
    --out "$ck" --steps "$STEPS" --pack 1 --batch 8 --seq 1024 --save-every 0 --log-every 200 \
    "${args[@]}" > "$log" 2>&1
  echo "[$name] 训练 rc=$?"
  mkdir -p /root/autodl-tmp/eval/board
  CUDA_VISIBLE_DEVICES=$gpu $PY /root/_chat_eval_run.py --ckpt "$ck" --name "$name" --out "/root/autodl-tmp/eval/chat37_${name}.json" > "/root/_eval_${name}_chat.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu $PY ops/eval/_eval_letter30.py --ckpt "$ck" --name "$name" --out "/root/autodl-tmp/eval/letter30_${name}.json" > "/root/_eval_${name}_letter.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu $PY ops/eval/_board610_run.py --ckpt "$ck" --out "/root/autodl-tmp/eval/board/sft_${name}_610.jsonl" > "/root/_eval_${name}_610.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu $PY ops/eval/_eval_en.py --ckpt "$ck" --out "/root/autodl-tmp/eval/en150_${name}.json" > "/root/_eval_${name}_en.log" 2>&1
  touch "/root/_sft_${name}.done"
  echo "[$name] 完成 $(date '+%F %T')"
}

echo "===================== SFT 矩阵 $(date '+%F %T') base=$BASE steps=$STEPS ====================="

# 第 1 波：d1（mix 加权） vs d2（无 mix 对照）
run_arm d1 0 --lr 2.5e-6 --warmup 100 --mix "$MIXJSON" &
run_arm d2 1 --lr 2.5e-6 --warmup 100 &
wait

# 第 2 波：d3（书信加权 ×2） vs d4（3 遍）
MIX3='{"empathy*":2.5,"crisis":2.0,"persona":2.0,"chat_multi*":1.5,"letter*":3.0,"tool_call":1.0,"code*":0.6,"know":0.6,"cot*":0.6,"default":1.0}'
run_arm d3 0 --lr 2.5e-6 --warmup 100 --mix "$MIX3" &
run_arm d4 1 --lr 2.5e-6 --warmup 100 --steps "$(steps_for 3)" --mix "$MIXJSON" &
wait

# 第 3 波：d5（小 lr） vs d6（翻译加权 ×2）
MIX6='{"empathy*":2.5,"crisis":2.0,"persona":2.0,"chat_multi*":1.5,"letter*":1.2,"translation":2.0,"tool_call":1.0,"code*":0.6,"know":0.6,"cot*":0.6,"default":1.0}'
run_arm d5 0 --lr 1.5e-6 --warmup 100 --mix "$MIXJSON" &
run_arm d6 1 --lr 2.5e-6 --warmup 100 --mix "$MIX6" &
wait

# 第 4 波：d7（无 tool 降权，保 610） vs d8（更狠的说话加权）
MIX7='{"empathy*":2.0,"crisis":1.5,"persona":1.5,"chat_multi*":1.2,"letter*":1.2,"tool_call":1.0,"code*":0.8,"know":0.8,"cot*":0.8,"default":1.0}'
MIX8='{"empathy*":3.5,"crisis":2.5,"persona":2.5,"chat_multi*":2.0,"letter*":1.5,"tool_call":1.0,"code*":0.5,"know":0.5,"cot*":0.5,"default":0.7}'
run_arm d7 0 --lr 2.5e-6 --warmup 100 --mix "$MIX7" &
run_arm d8 1 --lr 2.5e-6 --warmup 100 --mix "$MIX8" &
wait

# 第 5 波：delivery3 = delivery2 + 2,903 领域 + 2,000 工具变体 + 2,000 翻译（冲小分）
DATA3=/root/autodl-tmp/delivery3.jsonl
if [ -f "$DATA3" ]; then
  run_arm d9 0 --data "$DATA3" --lr 2.5e-6 --warmup 100 --mix "$MIXJSON" &
  run_arm d10 1 --data "$DATA3" --lr 2.5e-6 --warmup 100 &
  wait
fi

# 第 6 波：delivery4 = delivery3 + 3,000 安全 + 2,000 逻辑 CoT + 6,000 医学百科知识（冲安全/知识/推理）
DATA4=/root/autodl-tmp/delivery4.jsonl
if [ -f "$DATA4" ]; then
  run_arm d11 0 --data "$DATA4" --lr 2.5e-6 --warmup 100 --mix "$MIXJSON" &
  run_arm d12 1 --data "$DATA4" --lr 2.5e-6 --warmup 100 &
  wait
fi

echo "===================== SFT 矩阵完成 $(date '+%F %T') ====================="
ls -lh "$OUT"/*.pt 2>/dev/null | tail -10
