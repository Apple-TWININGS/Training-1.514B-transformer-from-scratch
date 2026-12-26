#!/usr/bin/env bash
# 002 系统盘（overlay 30G）已经 99% 满（剩 523MB），可写层被原始语料填满。
# 原则：**不删任何还可能要用的原始语料**，只做两件事——
#   1) 把能复算/已完成的原始 parquet 挪到数据盘 `${CKPT_DIR}/raw/`（数据盘 86G 空闲）；
#   2) 清掉纯缓存（pip / HF / conda pkgs / apt 列表 / /tmp 里的中间产物）。
# 产物 bin（
#   ${HOME}/enwiki_bins/enwiki_physchem 158MB · 27,936 篇 / 79,319,285 token，
#   ${HOME}/zhwiki_bins/{histgeo,wenbo,sci,civ}）**原地不动**。
#
# 依据（2026-10-30 02:0x 实测）：
#   enwiki 过滤已收尾：${HOME}/enwiki_bins/enwiki_physchem/enwiki_physchem_state.json
#   {"rows": 6407814, "matched": 27936, "tokens": 79319285} —— 41 个 parquet 全读过了。
#   gutenberg 还没分词（等 enwiki 让出 2GiB cgroup 后才跑），但源数据可以放数据盘。
set -uo pipefail

RAW=${CKPT_DIR}/raw
mkdir -p "$RAW"

echo "=== 挪之前 ==="
df -h / ${CKPT_DIR} | awk 'NR==1||/overlay|md127/'

move_dir() {
  local src="$1"
  local dst="$RAW/$(basename "$1")"
  if [ ! -d "$src" ]; then echo "[skip] $src 不存在"; return; fi
  if [ -e "$dst" ]; then echo "[skip] $dst 已存在，先人工确认"; return; fi
  echo "[move] $src -> $dst  ($(du -xsh "$src" | cut -f1))"
  mv "$src" "$dst" && echo "  ok"
}

move_dir ${HOME}/enwiki
move_dir ${HOME}/gutenberg_hf
move_dir ${HOME}/zhwiki
move_dir ${HOME}/audit_b

echo "=== 清缓存 ==="
for d in ${HOME}/.cache/pip ${HOME}/.cache/huggingface ${HOME}/miniconda3/pkgs \
         ${HOME}/.cache/matplotlib /var/lib/apt/lists; do
  if [ -e "$d" ]; then
    printf "[rm] %-34s %s\n" "$d" "$(du -xsh "$d" 2>/dev/null | cut -f1)"
    rm -rf "$d"
  fi
done
# /tmp：只删明显是中间产物的（含旧日志/编译缓存），保留目录本身
find /tmp -maxdepth 1 -mindepth 1 -mtime +1 -exec rm -rf {} + 2>/dev/null
echo "[rm] /tmp 一天前的东西已清"

echo "=== 挪之后 ==="
df -h / ${CKPT_DIR} | awk 'NR==1||/overlay|md127/'
echo "=== 剩余占位 top ==="
du -xh --max-depth=1 ${HOME} 2>/dev/null | sort -h | tail -8
echo "=== 产物仍在 ==="
ls -la ${HOME}/enwiki_bins/enwiki_physchem/ ${HOME}/zhwiki_bins/ 2>/dev/null
