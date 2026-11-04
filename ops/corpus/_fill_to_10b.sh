#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# **补到 10B token**（分波下载 → 清洗 → 删 parquet，控制磁盘）
#
# ## 现状与目标
#
#   已有  zh-65k      2.179B   （zh 0–19 片，过滤后）
#         zh-new-65k  0.870B   （zh 200–207 片，过滤后）
#         bins        0.779B   （本机切的 wiki）
#         ────────────────────
#         合计        3.828B   ⇒ 要 ≥10B，**缺 6.2B**
#
# ## 为什么只补 zh 这一路
#
#   ① 管道已验证（下载 22 MB/s、清洗 8 进程、篇内重复闸判别力 0.96 vs 0.0）
#   ② 每片 ≈ 928 MB 原始 → **0.109B token**（过滤后）⇒ 60 片 = 6.54B，正好够
#   ③ 磁盘只有 46 GB：60 片 parquet 要 53 GB，**装不下** ⇒ 必须分波
#
# ## 分波策略（每波 10 片）
#
#   下 10 片（9.3 GB，约 7 分钟）→ 清洗（约 5 分钟，产出 1.09B token / 2.2 GB）
#   → **删 parquet** → 下一波
#
#   峰值磁盘 ≈ 已有 bins 28 GB + 一波 parquet 9 GB = 37 GB < 46 GB ✓
#   总耗时 6 波 × 12 分钟 ≈ **72 分钟**
#
# ## 铁律
#
#   · 只删**本脚本自己下下来的 parquet**（`zh-raw-N/`），不碰别的东西
#   · 每波结束打印累计 token 与磁盘，可以中途 Ctrl-C，重跑会跳过已处理的片
#   · 清洗用 `--max-doc-rep 12`（篇内重复闸），这是今天用 3000 步训练换来的参数
# ═══════════════════════════════════════════════════════════════════════════
set -u
T=/root/autodl-tmp
PY=/root/miniconda3-py311/bin/python
OUT=$T/zh-more-65k          # 新补的 bin 都进这里
LOG=$T/_fill10b.log
START=${START:-20}          # 从第几片开始（0–19 和 200–207 已有）
PER_WAVE=${PER_WAVE:-10}
WAVES=${WAVES:-4}           # 4 波 × 10 片 = 40 片 ≈ +4.36B → 合计 8.19B
TARGET_B=${TARGET_B:-10.3}  # 达到这个总 token 就停

say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

mkdir -p "$OUT"
say "════ 补数开始 · 目标 ${TARGET_B}B · 从第 ${START} 片起 · 每波 ${PER_WAVE} 片 ════"
df -h $T | tail -1 | sed 's/^/  磁盘 /'

existing() {
  #: 三路已有 + 新补的（bins 用字节数反算，最可靠）
  local a b c d
  a=$(find $T/zh-65k -name '*.bin' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print int(s/2)}')
  b=$(find $T/zh-new-65k -name '*.bin' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print int(s/2)}')
  c=$(find $T/mnbvc-65k/bins-extracted -name '*.bin' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print int(s/2)}')
  d=$(find $OUT -name '*.bin' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print int(s/2)}')
  echo $(( ${a:-0} + ${b:-0} + ${c:-0} + ${d:-0} ))
}

wave=0
while [ $wave -lt $WAVES ]; do
  wave=$((wave + 1))
  s=$(( START + (wave - 1) * PER_WAVE ))
  raw=$T/zh-raw-w$wave

  cur=$(existing)
  say "──── 第 $wave 波 · 第 $s 片起 · 当前累计 $(awk -v c=$cur 'BEGIN{printf "%.3f", c/1e9}')B ────"

  # 已达标就提前收工
  if awk -v c=$cur -v t=$TARGET_B 'BEGIN{exit !(c/1e9 >= t)}'; then
    say "  ✓ 已达 ${TARGET_B}B，停止"
    break
  fi

  say "  ① 下载 $PER_WAVE 片 → $raw"
  env HF_ENDPOINT=https://hf-mirror.com $PY -u $T/_dl_zh.py \
      --files $PER_WAVE --start $s --out "$raw" 2>&1 | tail -3 | sed 's/^/     /' | tee -a "$LOG"

  n=$(ls -1 "$raw/data/"*.parquet 2>/dev/null | wc -l)
  if [ "$n" -eq 0 ]; then
    say "  ✗ 一片都没下到，停（检查网络/镜像）"
    break
  fi
  say "  ✓ 下到 $n 片"

  say "  ② 清洗 + tokenize（8 进程，篇内重复闸 12%）"
  $PY -u $T/_zh_clean_tok.py --src "$raw/data" --out "$OUT" \
      --procs 8 --min-score 0.5 --max-doc-rep 12 2>&1 | tail -4 | sed 's/^/     /' | tee -a "$LOG"

  say "  ③ 删本波 parquet（$raw）"
  rm -rf "$raw"

  cur=$(existing)
  say "  累计 $(awk -v c=$cur 'BEGIN{printf "%.3f", c/1e9}')B token · 磁盘 $(df -h $T | tail -1 | awk '{print $4}') 空闲"
done

final=$(existing)
say "════ 结束 ════"
say "  **总 token $(awk -v c=$final 'BEGIN{printf "%.3f", c/1e9}')B**"
say "  新补的 bin 在 $OUT"
say "  下一步：跑 _build_corpus2.py 把它并进 corpus-all2，再起从零训练"
