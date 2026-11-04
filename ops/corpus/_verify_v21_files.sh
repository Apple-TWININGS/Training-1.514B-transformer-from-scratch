#!/bin/bash
# 002：核对 v21 三个新 profile 的字节数（删本地前最后一道确认）
set -u
PY=/root/miniconda3/bin/python
for p in guten_books guten_phil stem_text; do
  d=/root/autodl-tmp/corpus-v21/$p
  if [ ! -d "$d" ]; then echo "$p: 目录不存在"; continue; fi
  got=$(du -sb "$d" --exclude=state.json 2>/dev/null | cut -f1)
  st="$d/state.json"
  if [ -f "$st" ]; then
    want=$($PY -c "import json,sys; s=json.load(open('$st')); print(s['tokens']*2)")
    echo "$p: 远端字节 $got / 期望 $want → $([ "$got" = "$want" ] && echo 一致 || echo 不一致)"
  else
    echo "$p: 远端字节 $got（无 state.json）"
  fi
done
ls -l /root/autodl-tmp/corpus-v21/*/ | grep -E '\.bin' | awk '{printf "  %-28s %12d\n", $9, $5}'
