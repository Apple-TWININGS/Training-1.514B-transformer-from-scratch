#!/bin/bash
# CPT v2 1B pilot: 快照里程碑 checkpoint（只新增、不删除）。
#
# 训练器 _train_1b_v2_smoke.py 只维护 <out>/latest.pt（每 save-every 步原子覆盖），
# 本身不保留历史 step 文件。本 watcher 每 30s 读一次 latest.pt 的 step，在达到
# 里程碑时把它复制到 snapshots/ 并记 md5。覆盖：
#   - 1/3 新步数：step >= 234696（首个 >= 该步的 save，预计 235000）
#   - 2/3 新步数：step >= 236391（预计 236500）
#   - 最终：      step >= 238087（训练器在 total_steps 处强制保存）
# 由 _launch_cpt_v20_pilot.sh 启动；也可单独运行（幂等：已有标记/快照则跳过）。
set -u
OUT=${OUT:-/root/autodl-tmp/ckpt_cpt_v2/pilot_1b}
SNAP=${SNAP:-/root/autodl-tmp/ckpt_cpt_v2/snapshots}
DONE=${DONE:-/root/_cpt_v20_pilot_done}
PY=${PY:-/root/miniconda3/bin/python}
MILESTONES=${MILESTONES:-"234696 236391 238087"}
mkdir -p "$SNAP"

log() { echo "[$(date '+%F %T')] $*"; }

read_step() {
  "$PY" - "$OUT/latest.pt" <<'PY' 2>/dev/null || echo 0
import sys, torch
try:
    d = torch.load(sys.argv[1], map_location="cpu", mmap=True, weights_only=False)
    print(int(d.get("step", 0)))
except Exception:
    print(0)
PY
}

snapshot() { # $1=milestone, $2=step
  local m=$1 step=$2
  local dest="$SNAP/pilot_1b_step${step}_ctp${m}.pt"
  if [ -f "$dest" ]; then log "snapshot already exists: $dest"; return 0; fi
  log "snapshot: milestone=$m actual_step=$step -> $dest (copying latest.pt)"
  if cp "$OUT/latest.pt" "$dest.part" && mv "$dest.part" "$dest"; then
    md5sum "$dest" > "$dest.md5"
    log "snapshot done: $(cat "$dest.md5")"
    return 0
  fi
  log "WARN: snapshot copy failed for milestone $m (will retry)"
  return 1
}

log "watcher started: OUT=$OUT SNAP=$SNAP milestones='$MILESTONES'"
while true; do
  step=$(read_step)
  for m in $MILESTONES; do
    marker="$SNAP/.done_$m"
    if [ ! -f "$marker" ] && [ "$step" -ge "$m" ]; then
      if snapshot "$m" "$step"; then touch "$marker"; fi
    fi
  done
  last=$(echo "$MILESTONES" | awk '{print $NF}')
  if [ -s "$DONE" ] && [ -f "$SNAP/.done_$last" ]; then
    log "training done marker present and final snapshot exists; watcher exiting (step=$step)"
    exit 0
  fi
  if [ -s "$DONE" ]; then
    log "training done but final snapshot missing (step=$step); keeping watch"
  fi
  sleep 30
done
