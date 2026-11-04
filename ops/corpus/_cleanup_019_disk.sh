#!/usr/bin/env bash
# 019（DESKTOP-…/nma1b，A800 无卡在跑）系统盘 overlay 30G 已用 28G（剩 2.6G）。
# 数据盘 /root/autodl-tmp 还有 32G 空闲，所以**不删数据，只搬家和清纯缓存**：
#   1) /root/.ollama 12G（下载的 ollama 模型）→ 数据盘，之后要跑得设
#      OLLAMA_MODELS=/root/autodl-tmp/ollama_models（本次不动 ollama 服务）；
#   2) dedup5 / dedup_code / dedup15 / SMAVE 这些中间产物 → 数据盘 raw019/；
#   3) 纯缓存直接删：/tmp/torchinductor_root 1.9G（triton/inductor 编译缓存，会自动重建）、
#      /root/.cache/pip 191M。
# 依据：2026-10-30 03:5x `du -xh --max-depth=1 /root` 实测，无 python 进程在跑。
set -uo pipefail

RAW=/root/autodl-tmp/raw019
mkdir -p "$RAW"

echo "=== 挪之前 ==="
df -h / /root/autodl-tmp | awk 'NR==1||/overlay|md127/'

move_dir() {
  local src="$1" dst="$RAW/$(basename "$1")"
  [ -d "$src" ] || { echo "[skip] $src 不存在"; return; }
  [ -e "$dst" ] && { echo "[skip] $dst 已存在"; return; }
  printf "[move] %-28s %s\n" "$src" "$(du -xsh "$src" | cut -f1)"
  mv "$src" "$dst" && echo "  ok"
}

move_dir /root/.ollama
move_dir /root/dedup5
move_dir /root/dedup_code
move_dir /root/dedup15
move_dir /root/SMAVE

echo "=== 清缓存 ==="
rm -rf /tmp/torchinductor_root && echo "[rm] /tmp/torchinductor_root"
rm -rf /root/.cache/pip && echo "[rm] /root/.cache/pip"
rm -rf /tmp/_smoke_init_a /tmp/_smoke_init_b && echo "[rm] /tmp/_smoke_init_*"

echo "=== 挪之后 ==="
df -h / /root/autodl-tmp | awk 'NR==1||/overlay|md127/'
du -xh --max-depth=1 /root 2>/dev/null | sort -h | tail -6
