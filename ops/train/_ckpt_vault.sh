#!/bin/bash
# 滚动保存带优化器的检查点（sidecar，不碰训练进程）
#
# 为什么：latest.pt 每 save_every 步就被覆盖，早期状态不可追。若某段数据/配比把模型带坏，
# 需要能回到"坏之前"的那一步继续训 —— 那必须带 optimizer（Adam 一阶/二阶矩），
# 否则续训前几百步会明显抖动。
#
# 做法：每 20 分钟看一次 latest.pt 的 mtime/step，变了就复制成 resume_<step>.pt，
#       只保留最近 N 份（默认 3），旧的自动删。全程只读训练目录 + 写同盘新文件。
#
# 用法：bash ops/train/_ckpt_vault.sh [保留份数]
set -u
KEEP="${1:-3}"
CK=/root/autodl-tmp/ckpt_31b_v2
LATEST=$CK/latest.pt
VAULT=$CK/vault
mkdir -p "$VAULT"
STATE=$VAULT/.last_step

get_step() {
  /root/miniconda3/bin/python - "$1" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True)
print(int(ck.get("step") or 0))
PY
}

while true; do
  if [ -f "$LATEST" ]; then
    STEP=$(get_step "$LATEST" 2>/dev/null || echo 0)
    LAST=$(cat "$STATE" 2>/dev/null || echo 0)
    if [ "$STEP" -gt 0 ] && [ "$STEP" != "$LAST" ]; then
      #: 只有跨过 100k 才留一份，避免每个 500 步都存
      if [ $(( STEP / 100000 )) -gt $(( LAST / 100000 )) ] || [ "$LAST" = "0" ]; then
        DST=$VAULT/resume_$(printf "%09d" "$STEP").pt
        if [ ! -f "$DST" ]; then
          echo "[$(date +%H:%M:%S)] 复制 step $STEP → $DST"
          cp --reflink=auto "$LATEST" "$DST"
          echo "$STEP" > "$STATE"
          ls -1t "$VAULT"/resume_*.pt 2>/dev/null | tail -n +$((KEEP + 1)) | while read -r old; do
            echo "  删除旧点 $(basename "$old")"
            rm -f "$old"
          done
        fi
      else
        echo "$STEP" > "$STATE"
      fi
    fi
  fi
  sleep 1200
done
