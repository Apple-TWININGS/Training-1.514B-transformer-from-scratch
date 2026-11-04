#!/bin/bash
# 051：书库 OCR 流水线（多进程、断点续跑、每完成一本记一行）
#
# 用法：
#   bash _ocr_pipeline.sh [输入目录] [输出目录] [并发数]
#   bash _ocr_pipeline.sh /root/autodl-tmp/books /root/autodl-tmp/books_txt 12
#
# 特性：
#   * 只处理还没产出 .txt 的书（扫描到目录，天生可断点续跑）
#   * 并发跑 `_ocr_book.py`，每本一个进程；失败写 .failed 不阻塞队列
#   * 进度写 _ocr_progress.log 与 _ocr_done.tsv（含字数/页数/耗时）
set -u
IN="${1:-/root/autodl-tmp/books}"
OUT="${2:-/root/autodl-tmp/books_txt}"
JOBS="${3:-12}"
PY=/root/miniconda3/bin/python
PROG=/root/autodl-tmp/_ocr_progress.log
DONE=/root/autodl-tmp/_ocr_done.tsv
mkdir -p "$OUT"
: >> "$PROG"
[ -f "$DONE" ] || printf "file\tchars\ttime_s\tstatus\n" > "$DONE"

echo "[$(date +%H:%M:%S)] 起点 · 输入 $IN · 输出 $OUT · 并发 $JOBS" >> "$PROG"
find "$IN" -type f -iname '*.pdf' | while read -r f; do
  rel="${f#$IN/}"
  txt="$OUT/${rel%.*}.txt"
  [ -s "$txt" ] && continue
  echo "$f|$txt"
done | xargs -P "$JOBS" -I{} bash -c '
  f="${1%%|*}"; txt="${1##*|}"
  t0=$(date +%s)
  if /root/miniconda3/bin/python -u /root/repo/ops/corpus/_ocr_book.py "$f" "$txt" >> /root/autodl-tmp/_ocr_worker.log 2>&1; then
    chars=$(wc -m < "$txt" 2>/dev/null || echo 0)
    rows=$(( $(date +%s) - t0 ))
    printf "%s\t%s\t%s\tdone\n" "$(basename "$f")" "$chars" "$rows" >> /root/autodl-tmp/_ocr_done.tsv
    echo "[$(date +%H:%M:%S)] done $(basename "$f") ${chars}字 ${rows}s" >> /root/autodl-tmp/_ocr_progress.log
  else
    printf "%s\t0\t0\tfailed\n" "$(basename "$f")" >> /root/autodl-tmp/_ocr_done.tsv
    echo "[$(date +%H:%M:%S)] FAIL $(basename "$f")" >> /root/autodl-tmp/_ocr_progress.log
  fi
' _ {}
echo "[$(date +%H:%M:%S)] 全部结束" >> "$PROG"
