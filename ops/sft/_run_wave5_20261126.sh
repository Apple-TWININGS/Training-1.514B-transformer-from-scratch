#!/bin/bash
# 第五波（2026-11-26 晚，按用户意见调整）：
#   · 不再造新对照臂（阶梯里对照已经够多），只跑两个「有信息量」的臂：
#       d9  = d6c（d5c + 复用旧 SFT 数据的五块弱项数据），2 epochs，加权 mix
#       d11 = d5c，**3 epochs**（多训一会儿），加权 mix
#   · 等 4 波矩阵跑完自动开。
set -u
cd "$(dirname "$0")/../.." || exit 2
BASE=/root/autodl-tmp/ckpt_100p/base100p.pt
OUT=/root/autodl-tmp/ckpt_100p
PY=/root/miniconda3/bin/python
MIX='{"empathy*":2.5,"crisis":2.0,"persona":2.0,"chat_multi*":1.5,"letter*":1.2,"identity*":1.5,"errbook":2.0,"halluc*":3.0,"honest*":3.0,"tool_call":1.0,"code*":0.6,"know":0.6,"knowledge":0.6,"cot*":0.6,"biz":0.6,"k12":0.8,"translation":1.0,"default":1.0}'
mkdir -p "$OUT" /root/autodl-tmp/eval/board

run_arm() {  # $1=name $2=gpu $3=data $4=epochs
  local name="$1" gpu="$2" data="$3" epochs="$4"
  local ck="$OUT/sft_${name}.pt"
  local log="/root/_sft_${name}.log"
  [ -f "/root/_sft_${name}.done" ] && { echo "[$name] 已完成，跳过"; return; }
  local rows steps
  rows=$(wc -l < "$data")
  steps=$($PY -c "import math;print(math.ceil($epochs*$rows*257/(8*1024)))")
  echo "== [$name] $(date '+%F %T') GPU$gpu data=$(basename $data) epochs=$epochs rows=$rows steps=$steps"
  CUDA_VISIBLE_DEVICES=$gpu $PY -u ops/train/_sft_from_ckpt_051.py --init "$BASE" --sft "$data" \
    --out "$ck" --steps "$steps" --pack 1 --batch 8 --seq 1024 --save-every 0 --log-every 200 \
    --lr 2.5e-6 --warmup 100 --mix "$MIX" > "$log" 2>&1
  echo "[$name] 训练 rc=$?"
  CUDA_VISIBLE_DEVICES=$gpu $PY /root/_chat_eval_run.py --ckpt "$ck" --name "$name" --out "/root/autodl-tmp/eval/chat37_${name}.json" > "/root/_eval_${name}_chat.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu $PY ops/eval/_eval_letter30.py --ckpt "$ck" --name "$name" --out "/root/autodl-tmp/eval/letter30_${name}.json" > "/root/_eval_${name}_letter.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu $PY ops/eval/_board610_run.py --ckpt "$ck" --out "/root/autodl-tmp/eval/board/sft_${name}_610.jsonl" > "/root/_eval_${name}_610.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu $PY ops/eval/_eval_en.py --ckpt "$ck" --out "/root/autodl-tmp/eval/en150_${name}.json" > "/root/_eval_${name}_en.log" 2>&1
  touch "/root/_sft_${name}.done"
  echo "[$name] 完成 $(date '+%F %T')"
}

echo "===================== 第五波（d6c + 长训） $(date '+%F %T') ====================="
run_arm d5c_w_e3 0 /root/autodl-tmp/ladder_d6c.jsonl 3 &
wait
echo "===================== 第五波完成 $(date '+%F %T') ====================="
touch /root/_sft_wave5.done
