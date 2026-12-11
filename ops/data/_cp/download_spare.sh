#!/bin/bash
set -u
DL=/root/autodl-tmp/_dl/codeparrot
BASE="https://hf-mirror.com/datasets/codeparrot/codeparrot-clean/resolve/main"
for i in 17 18 19 20; do
  n=$(printf "%012d" "$i")
  f="$DL/file-$n.json.gz"
  [ -f "$f" ] && gzip -t "$f" 2>/dev/null && { echo "[skip] $n"; continue; }
  for try in 1 2 3 4; do
    curl -L --fail --retry 0 --connect-timeout 20 --max-time 1200 \
         --speed-time 60 --speed-limit 1024 -C - -sS -o "$f" "$BASE/file-$n.json.gz" \
         && gzip -t "$f" 2>/dev/null && { echo "[ok] $n $(stat -c%s "$f")"; break; }
    echo "[retry] $n $try"; sleep $((try * 3))
  done
done
echo SPARE_DONE
