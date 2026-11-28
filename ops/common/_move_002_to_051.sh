#!/bin/bash
# 002 → 051 冷存储搬迁（2026-11-28 06:25）
# 只搬「已完成使命、002 不再需要」的大件；**先校验大小一致，再从 002 删除**。
set -u
export SSH_ASKPASS=/root/_ask051.sh SSH_ASKPASS_REQUIRE=force
SCP='-P 15553 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20'
SRC=/root/autodl-tmp
DST=root@36.137.238.251:/root/autodl-tmp/from002
LOG=/root/_move051.log
: > "$LOG"

echo "== [$(date '+%F %T')] 建 051 目标目录" | tee -a "$LOG"
setsid -w ssh -p 15553 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@36.137.238.251 \
  "mkdir -p /root/autodl-tmp/from002" 2>&1 | tail -1 | tee -a "$LOG"

move_one() {
  name=$1
  src="$SRC/$name"
  [ -e "$src" ] || { echo "SKIP $name (missing)"; return; }
  local_size=$(du -sb "$src" | awk '{print $1}')
  echo "== [$(date '+%F %T')] 搬 $name ($(du -sh "$src" | awk '{print $1}'))" | tee -a "$LOG"
  setsid -w scp $SCP -r "$src" "$DST/" >>"$LOG" 2>&1
  rc=$?
  echo "scp rc=$rc" | tee -a "$LOG"
  [ $rc -ne 0 ] && return
  # 校验：051 上的字节数
  remote_size=$(setsid -w ssh -p 15553 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@36.137.238.251 \
      "du -sb /root/autodl-tmp/from002/$name" 2>/dev/null | awk '{print $1}')
  echo "size check: src=$local_size dst=$remote_size" | tee -a "$LOG"
  if [ "$local_size" = "$remote_size" ]; then
    echo "== [$(date '+%F %T')] 校验通过，删除 002 上的 $name" | tee -a "$LOG"
    rm -rf "$src"
  else
    echo "!! 校验不一致，保留 002 上的 $name" | tee -a "$LOG"
  fi
}

move_one ckpt_31b_v2
# corpus-v22 用户指示不搬（仍留在 002）
echo "== [$(date '+%F %T')] 搬迁完成" | tee -a "$LOG"
df -h /root/autodl-tmp | tail -1 | tee -a "$LOG"
df -h /root/autodl-tmp | tail -1
touch /root/_move051.done
