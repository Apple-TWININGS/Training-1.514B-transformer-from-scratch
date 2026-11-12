#!/bin/bash
# 滚动保存带优化器的 resume 点（简化版：从 log.jsonl 读 step，不再 torch.load 17GB）
#
# 规则：
#   · 每 10 分钟看一次最新 step
#   · 跨过 100k 的整数边界 → 复制一份 resume_<step>.pt（含 model+opt）
#   · 只保留最近 KEEP 份（默认 3），旧的自动删
#
# 用法：bash ops/train/_ckpt_vault.sh [KEEP]
set -u
KEEP="${1:-3}"
CK=/root/autodl-tmp/ckpt_31b_v2
LATEST=$CK/latest.pt
VAULT=$CK/vault
LOG=$CK/log.jsonl
STATE=$VAULT/.last_bucket
mkdir -p "$VAULT"

log() { echo "[$(date '+%F %T')] $*"; }
log "启动 · KEEP=$KEEP · VAULT=$VAULT"

while true; do
  if [ -f "$LATEST" ] && [ -f "$LOG" ]; then
    STEP=$(tail -n 1 "$LOG" | sed -n 's/.*"step": *\([0-9]*\).*/\1/p')
    if [ -n "${STEP:-}" ]; then
      BUCKET=$(( STEP / 100000 ))
      LAST=$(cat "$STATE" 2>/dev/null || echo -1)
      if [ "$BUCKET" -gt "$LAST" ]; then
        DST=$VAULT/resume_$(printf "%09d" "$STEP").pt
        if [ ! -f "$DST" ]; then
          log "step $STEP → 复制到 $(basename "$DST")（$(du -h --apparent-size "$LATEST" | cut -f1)）"
          #: XFS 支持 reflink，秒级且不额外占空间；不支持则自动退化为普通复制
          if cp --reflink=auto "$LATEST" "$DST" 2>/dev/null; then
            log "  完成（$(du -h --apparent-size "$DST" | cut -f1)）"
          else
            log "  ⚠️ 复制失败，下一轮重试"
            continue
          fi
        fi
        echo "$BUCKET" > "$STATE"
        #: 超出 KEEP 的旧点删掉
        ls -1t "$VAULT"/resume_*.pt 2>/dev/null | tail -n +$((KEEP + 1)) | while read -r old; do
          log "  删除旧点 $(basename "$old")"
          rm -f "$old"
        done
        df -h /root/autodl-tmp | tail -1 | sed 's/^/  磁盘 /' | while read -r l; do log "$l"; done
      fi
    fi
  fi
  sleep 600
done
