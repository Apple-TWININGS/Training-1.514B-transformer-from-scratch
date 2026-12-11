#!/bin/bash
# Download 16 codeparrot-clean shards from hf-mirror with retries.
set -u
DL=/root/autodl-tmp/_dl/codeparrot
mkdir -p "$DL"
BASE="https://hf-mirror.com/datasets/codeparrot/codeparrot-clean/resolve/main"

fetch_one() {
  local i="$1"
  local n=$(printf "%012d" "$i")
  local f="$DL/file-$n.json.gz"
  local url="$BASE/file-$n.json.gz"
  if [ -f "$f" ] && gzip -t "$f" 2>/dev/null; then
    echo "[skip] $n ok $(stat -c%s "$f")"
    return 0
  fi
  for try in 1 2 3 4; do
    curl -L --fail --retry 0 --connect-timeout 20 --max-time 1200 \
         --speed-time 60 --speed-limit 1024 -C - -sS -o "$f" "$url" \
         && gzip -t "$f" 2>/dev/null \
         && { echo "[ok] $n try=$try $(stat -c%s "$f")"; return 0; }
    echo "[retry] $n try=$try"
    sleep $((try * 3))
  done
  echo "[FAIL] $n"
  return 1
}
export -f fetch_one
export DL BASE

seq 1 16 | xargs -P 6 -I{} bash -c 'fetch_one {}'

echo "== summary =="
ls -l "$DL" | tail -20
du -sh "$DL"
fail=0
for i in $(seq 1 16); do n=$(printf "%012d" "$i"); gzip -t "$DL/file-$n.json.gz" 2>/dev/null || { echo "BAD $n"; fail=1; }; done
echo "DONE fail=$fail"
