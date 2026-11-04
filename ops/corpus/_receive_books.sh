#!/bin/bash
# 051：守着上传目录，**来一个包就校验/解包一个**，慢传也不阻塞。
# 用法：bash _receive_books.sh <目录> [起始包号]
set -u
DIR="${1:-/root/autodl-tmp/uploads}"
FROM="${2:-7}"
LOG=/root/autodl-tmp/receive_books.log
mkdir -p "$DIR" /root/autodl-tmp/books
: >> "$LOG"
echo "[$(date +%H:%M:%S)] worker 启动 · 监视 $DIR · 从 part$FROM 起" >> "$LOG"

for i in $(seq "$FROM" 99); do
  z="$DIR/books_part$i.zip"
  # 等文件出现且大小稳定（30 秒内不再增长）才算传完
  while [ ! -f "$z" ]; do sleep 20; done
  prev=0
  while true; do
    cur=$(stat -c %s "$z" 2>/dev/null || echo 0)
    [ "$cur" = "$prev" ] && [ "$cur" -gt 0 ] && break
    prev=$cur
    sleep 30
  done
  echo "[$(date +%H:%M:%S)] 收到 books_part$i.zip · $((cur/1024/1024)) MB" >> "$LOG"
  out="/root/autodl-tmp/books/part$i"
  mkdir -p "$out"
  if /root/miniconda3/bin/python - "$z" "$out" >> "$LOG" 2>&1 <<'EOF'
import sys, zipfile, pathlib
z, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
with zipfile.ZipFile(z) as f:
    bad = f.testzip()
    if bad:
        print("  ✗ 压缩包损坏：", bad); sys.exit(1)
    n = len(f.namelist())
    f.extractall(out)
print(f"  ✓ 解包 {n} 个文件 → {out}")
EOF
  then
    mv "$z" "$z.done"
  else
    mv "$z" "$z.bad"
  fi
done
