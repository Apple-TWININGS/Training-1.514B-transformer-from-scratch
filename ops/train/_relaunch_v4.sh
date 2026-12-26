#!/bin/bash
# 2026-11-22 重启入口 v4：mid 段中文回补（见 _mix_v4_midzh.json 的 _comment）
#
# 为什么重启：75% 切到 mid 后，base_75 探针 12 题里 9 题答英文（"I am a student of class XII…"），
# 78% 又漂回中文。mid 混料的中文只有 17.9%，改到 ≈43% 后再跑剩下的 mid + decay。
#
# 前置检查（本脚本会做）：
#   1. latest.pt 是否足够新（< 15 分钟），否则等一轮 500 步
#   2. 记录当前 step，重启后核对是否从同一 step 续上
#
# 用法：bash ${HOME}/repo/ops/train/_relaunch_v4.sh
set -eu
cd ${HOME}/repo || exit 1

MIXFILE=${HOME}/repo/ops/train/_mix_v4_midzh.json
LOG=${HOME}/_train_v1416_r15.log
OUT=${CKPT_DIR}/ckpt_31b_v2

# ── 0. 先看 checkpoint 新旧 ───────────────────────────────────────────
echo "== latest.pt: $(ls -l --time-style=+%F_%T "$OUT/latest.pt" | awk '{print $6, $7}')"
echo "== 当前 step: $(tail -1 "$OUT/log.jsonl")"
AGE=$(( $(date +%s) - $(stat -c %Y "$OUT/latest.pt") ))
if [ "$AGE" -gt 900 ]; then
  echo "⚠️ latest.pt 已 $((AGE/60)) 分钟未更新，等下一个 500 步再重启更稳（最多 15 分钟）"
fi

# ── 1. 组混料 ────────────────────────────────────────────────────────
MIX=$(${HOME}/miniconda3/bin/python - "$MIXFILE" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
m.pop("_comment", None)
tot = {k: sum(v.values()) for k, v in m.items()}
zh = {k: sum(w for b, w in v.items() if b in ("zh_web", "ultrafine_zh", "books_zh", "zh_pro",
                                              "novel", "wiki", "annual_report", "judgement_zh",
                                              "mnbvc_clean", "instr_seed"))
      for k, v in m.items()}
for k in ("base", "mid", "decay"):
    print(f"# {k}: 权重和 {tot[k]:.2f} · 中文占比 {zh[k]/tot[k]:.1%}", file=sys.stderr)
print(json.dumps(m, ensure_ascii=False, separators=(",", ":")))
PY
)
echo "混料: $MIX"

# ── 2. 停旧进程 ──────────────────────────────────────────────────────
pkill -f 'torchrun.*_train_1b_v2' 2>/dev/null || true
sleep 6
pkill -KILL -f '_train_1b_v2.py' 2>/dev/null || true
sleep 3

# ── 3. 起新进程（参数与 v3 完全一致，只换 mix）────────────────────────
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 SAMPLER_FF=1 TRAIN_COMPILE=1
nohup ${HOME}/miniconda3/bin/python -u ${HOME}/miniconda3/bin/torchrun \
  --nproc_per_node=2 --master_port=29860 ops/train/_train_1b_v2.py \
  --micro 3 --seq 4096 --accum 8 --tokens 36000000000 \
  --out "$OUT" --stages 0.75,0.93 --lr 1.6e-4 \
  --mix "$MIX" --save-every 500 --log-every 20 \
  >> "$LOG" 2>&1 &
echo "launched pid=$! → $LOG"

sleep 90
echo "进程: $(pgrep -c -f '[o]ps/train/_train_1b_v2.py')"
grep -E '进入 (base|mid|decay)|配比乘数|resume|续训' "$LOG" | tail -3
tail -2 "$OUT/log.jsonl"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
