#!/bin/bash
# 002：分片切片跑那 4 个被 SIGKILL 的 profile（一个分片一个进程，跑完即释放内存）
set -u
PY=${HOME}/miniconda3/bin/python
LOG=${HOME}/qfull/_driver3.log
BIN=${CKPT_DIR}/corpus-v20
mkdir -p ${HOME}/qfull
: > "$LOG"

for p in news zh_extra skypile_019 skypile_worker; do
  d=${HOME}/qfull/$p
  nsh=$(ls $BIN/$p/*.bin 2>/dev/null | wc -l)
  echo "[$(date +%H:%M:%S)] ==== $p（$nsh 片）====" >> "$LOG"
  rm -rf "$d"
  for i in $(seq 0 $((nsh - 1))); do
    echo "[$(date +%H:%M:%S)] -- $p 分片 $i/$nsh" >> "$LOG"
    timeout 3600 "$PY" -u ${HOME}/_quality_score.py --root $BIN --profiles "$p" --rate 1.0 \
      --out "$d" --samples 50 --no-docs-jsonl --file-start "$i" --file-count 1 >> "$LOG" 2>&1
    echo "[$(date +%H:%M:%S)] -- $p 分片 $i 退出码 $?" >> "$LOG"
  done
  echo "[$(date +%H:%M:%S)] ==== $p 合并 ====" >> "$LOG"
  "$PY" ${HOME}/_qscore_merge_parts.py "$d" >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] ==== $p 完成 ====" >> "$LOG"
done
echo "[$(date +%H:%M:%S)] ALL DONE" >> "$LOG"
