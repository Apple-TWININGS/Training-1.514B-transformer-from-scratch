#!/bin/bash
# 002：等 OCR 书传齐（文件数连续 3 分钟不变）后，自动跑清洗+并入 books_zh
set -u
SRC=/root/autodl-tmp/corpus-v21/books_zh_src
LOG=/root/autodl-tmp/_ingest_watch.log
: >> "$LOG"
echo "[$(date +%H:%M:%S)] watcher 启动，监视 $SRC" >> "$LOG"
prev=-1
while true; do
  n=$(find "$SRC" -name '*.txt' 2>/dev/null | wc -l)
  if [ "$n" -gt 0 ] && [ "$n" = "$prev" ]; then
    echo "[$(date +%H:%M:%S)] 文件数稳定在 $n，开始清洗入库" >> "$LOG"
    break
  fi
  prev=$n
  sleep 180
done
/root/miniconda3/bin/python -u /root/_ingest_books.py >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 入库完成" >> "$LOG"
