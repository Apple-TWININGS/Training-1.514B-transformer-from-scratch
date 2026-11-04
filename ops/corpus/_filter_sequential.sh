#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# **A 方案：逐个 profile 过滤 → 校验 → 删该 profile 的源 bin**
#
# 为什么必须逐个来：磁盘只剩 18 GB，而全量产出要 17 GB —— 一次全跑会写满。
# 逐个处理时峰值只多出「一个 profile 的干净输出」（最大 code_plus 约 4 GB）。
#
# 安全纪律：
#   · 删源之前**必须**校验输出 bin 的字节数是 **偶数**（uint16）且 **> 输出下限**
#   · 校验不过就**不删**，报错并停
#   · 只删 `corpus-b1b/<profile>/` 下**本脚本刚过滤过的那个 profile**，别的一律不碰
#   · `pretrain500/*.pt` **完全不动**（那是唯一副本，等备份完成再另行处理）
# ═══════════════════════════════════════════════════════════════════════════
set -u
T=/root/autodl-tmp
PY=/root/miniconda3-py311/bin/python
SRC=$T/corpus-b1b
OUT=$T/corpus-clean
LOG=$T/_filter_seq.log

#: 按大小降序处理（大的先做，尽早腾出空间）
ORDER="code_plus cpp_plus en java_plus novel math_plus news en_plus go_plus ic2_lit ic2_film ic2_tech ic2_news en_plus3"

say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

mkdir -p "$OUT"
say "════ A 方案开始 · 逐个过滤 ════"
df -h $T | tail -1 | sed 's/^/  起始 /'

for prof in $ORDER; do
  pdir=$SRC/$prof
  [ -d "$pdir" ] || { say "  跳过 $prof（不存在）"; continue; }

  src_mb=$(du -sm "$pdir" 2>/dev/null | awk '{print $1}')
  out_bin=$OUT/$prof.bin

  #: 已经过滤过就跑过（断点续跑）
  if [ -f "$out_bin" ] && [ "$(stat -c %s "$out_bin")" -gt 1000000 ]; then
    say "  ⏭ $prof 已有干净输出（$(du -sm $out_bin | awk '{print $1}') MB），删源"
    rm -rf "$pdir"
    df -h $T | tail -1 | sed 's/^/     /'
    continue
  fi

  say "── 过滤 $prof（源 ${src_mb} MB）──"
  #: 用一个只含该 profile 的临时根目录（脚本按 root/<profile>/<bin> 找）
  rm -rf $T/_one && mkdir -p $T/_one
  ln -sfn "$pdir" "$T/_one/$prof"
  cp $SRC/manifest.json $T/_one/manifest.json 2>/dev/null || true

  #: ⚠️ 超时给 **4 小时**，不是 1 小时 —— `code_plus` 4.4 GB 在 0.85 MB/s 下要 86 分钟，
  #:    第一版写 `timeout 3600` 会在第 60 分钟把已跑 44 分钟的活儿杀掉。
  if ! timeout 14400 $PY -u $T/_audit_by_genre.py --root $T/_one --mode filter \
        --procs 1 --out "$OUT.tmp" >> "$LOG" 2>&1; then
    say "  ✗ $prof 过滤失败，**不删源**，停"
    exit 2
  fi
  #: 把 tmp 里唯一那个 bin 挪到正式位置
  tmpbin=$(find "$OUT.tmp" -name "$prof.bin" 2>/dev/null | head -1)
  if [ -z "$tmpbin" ]; then
    say "  ✗ $prof 没产出 bin，**不删源**，停"
    exit 3
  fi
  mv -f "$tmpbin" "$out_bin"
  rm -rf "$OUT.tmp"
  rm -rf $T/_one

  #: ⭐ 校验：必须存在、偶数字节、不小于 1 MB
  if [ ! -f "$out_bin" ]; then say "  ✗ 校验失败：输出不存在，**不删源**"; exit 4; fi
  bytes=$(stat -c %s "$out_bin")
  if [ $((bytes % 2)) -ne 0 ]; then say "  ✗ 校验失败：字节数 $bytes 是奇数，**不删源**"; exit 5; fi
  if [ "$bytes" -lt 1000000 ]; then say "  ✗ 校验失败：输出只有 $bytes 字节，**不删源**"; exit 6; fi
  ntok=$((bytes / 2))

  say "  ✓ $prof → $((ntok / 1000000))M token（$((bytes / 1024 / 1024)) MB）· 校验通过"
  rm -rf "$pdir"
  say "    已删源 $prof"
  df -h $T | tail -1 | sed 's/^/     /'
done

say ""
say "════ 完成 ════"
du -sh "$OUT" 2>/dev/null | sed 's/^/  干净输出 /'
echo -n "  bins: "; find "$OUT" -name '*.bin' | wc -l
df -h $T | tail -1 | sed 's/^/  ' 
say "  ⚠️ corpus-b1b 里若还有残留，是没在 ORDER 里的 profile，没动"
ls -1 "$SRC" 2>/dev/null | sed 's/^/    残留 /'
