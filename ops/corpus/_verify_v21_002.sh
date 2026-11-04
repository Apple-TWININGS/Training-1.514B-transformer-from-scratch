#!/bin/bash
# 002：核对 v21 上传结果（字节数 + token 数）
set -u
for d in guten_books guten_phil; do
  p=/root/autodl-tmp/corpus-v21/$d
  echo "== $d =="
  ls -l "$p" 2>/dev/null | tail -n +2 | awk '{printf "  %-24s %12d bytes\n", $9, $5}'
  if [ -f "$p/state.json" ]; then
    /root/miniconda3/bin/python - "$p/state.json" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1], encoding='utf-8'))
print(f"  state: {s['tokens']:,} token / {s['docs']:,} 篇 / {len(s['shards'])} 片")
EOF
  fi
done
df -BG /root/autodl-tmp | tail -1
