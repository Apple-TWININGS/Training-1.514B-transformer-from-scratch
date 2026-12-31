#!/bin/bash
# CPT v2 1B pilot launcher（002；2026-12-31 定稿）——「有卡就开跑」的一键脚本。
#
# 用法（002）：
#   bash /root/_launch_cpt_v20_pilot.sh
#
# 它做什么：
#   1) 检查 GPU（0 卡直接退出 3；1 卡 nproc=1/accum=16；>=2 卡 nproc=2/accum=8，
#      两种都保持 per_step=196,608 token）；
#   2) 把只读 base ckpt（/root/autodl-tmp/ckpt_a3/latest.pt，step 233000 / 45.8098B）
#      硬链接成 <out>/latest.pt（首次；后续断点续训自动从当前 latest 继续）；
#   3) 用 V19 验证过的 V2_CORP manifest 采样路径 + RELWARM，跑 1.0B token（5,087 步）；
#   4) 后台启动 + 单调递增日志；由 _watch_cpt_v20_pilot.sh 在 1/3、2/3、final 快照 ckpt。
#
# 不删除任何文件；base 只读（硬链接只为加载；训练保存用 tmp+os.replace 替换 latest，
# 不会改写 base inode 的内容）。
#
# 关键参数（与手写公式核对）：
#   base tokens_seen = 45,809,811,456；目标 = base + 1,000,000,000 = 46,809,811,456
#   total_steps = floor(46,809,811,456 / 196,608) = 238,087；新增 5,087 步
#   lr 2e-5；RELWARM=1 WARM_STEP0=233001 WARM_FLOOR=0.25 warmup=200
#   --stages 0.0,0.9978621：最后 ~509 步（新增步数的 10%）线性衰减到 5% 地板（1e-6）
#   --save-every 500 + 训练器在 total_steps 强制保存（已打补丁）
set -uo pipefail

BASE=${BASE:-/root/autodl-tmp/ckpt_a3/latest.pt}
CORP=${CORP:-/root/autodl-tmp/corpus-knowledge-cpt/cpt_v20_1b_pilot_mix_v3}
OUT=${OUT:-/root/autodl-tmp/ckpt_cpt_v2/pilot_1b}
SNAP=${SNAP:-/root/autodl-tmp/ckpt_cpt_v2/snapshots}
LOG=${LOG:-/root/_cpt_v20_pilot.log}
DONE=${DONE:-/root/_cpt_v20_pilot_done}
WATCH=${WATCH:-/root/_watch_cpt_v20_pilot.sh}
PY=/root/miniconda3/bin/python
TORCHRUN=/root/miniconda3/bin/torchrun
TARGET_TOKENS=46.809811456e9
LR=${LR:-1.5e-5}
BASE_STEP=233000

log() { echo "[$(date '+%F %T')] $*"; }

# --- 0) preflight ---
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
# 注意：无卡时 nvidia-smi -L 会往 stdout 打印 "No devices found."（rc=0），
# 不能用 wc -l —— 那会误判成 1 张卡。只数以 "GPU " 开头的行。
if [ "$NGPU" -lt 1 ]; then
  echo "NEED_GPU: nvidia-smi found 0 GPUs. Switch 002 to a GPU instance, then rerun: bash $0"
  exit 3
fi
if pgrep -f "python[0-9.]* .*_train_1b_v2_smoke\\.py" >/dev/null 2>&1; then
  echo "REFUSE: a _train_1b_v2_smoke.py python process is already running:"; pgrep -af "python[0-9.]* .*_train_1b_v2_smoke\\.py" | head -5
  exit 4
fi
[ -f "$BASE" ] || { echo "MISSING base ckpt: $BASE"; exit 5; }
[ -f "$CORP/manifest.json" ] || { echo "MISSING mix manifest: $CORP/manifest.json"; exit 5; }
mkdir -p "$OUT" "$SNAP" /root/autodl-tmp/ckpt_cpt_v2

# --- 1) base 只读校验（md5 只算一次）---
if [ ! -s "$OUT/_base.md5" ]; then
  log "recording base md5 (first time) ..."
  md5sum "$BASE" | tee "$OUT/_base.md5"
fi

# --- 2) 首次：硬链接 base 作为 latest.pt；后续：从已有 latest 续训 ---
if [ ! -f "$OUT/latest.pt" ]; then
  ln "$BASE" "$OUT/latest.pt"
  log "linked base -> $OUT/latest.pt"
fi
STEP=$("$PY" - "$OUT/latest.pt" <<'PY' 2>/dev/null || echo -1
import sys, torch
d = torch.load(sys.argv[1], map_location="cpu", mmap=True, weights_only=False)
print(int(d.get("step", 0)))
PY
)
if [ "$STEP" -lt 0 ]; then echo "ERROR: cannot read step from $OUT/latest.pt"; exit 6; fi
if [ "$STEP" -ge 238087 ]; then
  echo "PILOT ALREADY FINISHED: latest.pt step=$STEP (total_steps=238087). Nothing to launch."
  exit 0
fi
if [ "$STEP" -eq "$BASE_STEP" ]; then FF=0; else FF=1; fi

# --- 3) 卡数 -> nproc/accum（per_step 恒 196,608）---
if [ "$NGPU" -ge 2 ]; then NPROC=2; ACCUM=8; else NPROC=1; ACCUM=16; fi
PER_STEP=$((3 * 4096 * NPROC * ACCUM))
if [ "$PER_STEP" -ne 196608 ]; then echo "ERROR: per_step=$PER_STEP != 196608"; exit 7; fi

# --- 4) 启动训练（后台，日志追加）---
log "launching CPT v2 1B pilot v3: GPU=$NGPU nproc=$NPROC accum=$ACCUM per_step=$PER_STEP start_step=$STEP SAMPLER_FF=$FF LR=$LR"
log "corpus=$CORP  out=$OUT  log=$LOG"
: > "$DONE"
nohup setsid bash -c "cd /root/repo && env V2_CORP='$CORP' TRAIN_COMPILE=1 SAMPLER_FF=$FF SAMPLER_SELFTEST=1 RELWARM=1 WARM_STEP0=233001 WARM_FLOOR=0.25 EXPECT_STEP0=$STEP NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 PREFETCH_DEPTH=16 '$TORCHRUN' --nproc_per_node=$NPROC --master_port=29670 ops/train/_train_1b_v2_smoke.py --config config-1_5b.yaml --micro 3 --seq 4096 --accum $ACCUM --out '$OUT' --tokens $TARGET_TOKENS --stages 0.0,0.9978621 --mix '{}' --lr $LR --warmup 200 --save-every 500 --log-every 10 >> '$LOG' 2>&1; echo \"TRAIN_DONE exit=\$? \$(date '+%F %T')\" >> '$DONE'" > /dev/null 2>&1 &
TRAIN_PID=$!

# --- 5) 启动里程碑快照 watcher ---
if [ -f "$WATCH" ]; then
  nohup setsid bash "$WATCH" >> /root/_cpt_v20_pilot_watch.log 2>&1 &
  log "watcher started: $WATCH (log /root/_cpt_v20_pilot_watch.log)"
else
  log "WARN: watcher script not found at $WATCH; snapshots will NOT be taken automatically"
fi

sleep 20
log "=== log tail ($LOG) ==="
tail -n 8 "$LOG" 2>/dev/null || true
log "PIDs: train_wrapper=$TRAIN_PID; use: tail -f $LOG ; pgrep -af _train_1b_v2_smoke"
