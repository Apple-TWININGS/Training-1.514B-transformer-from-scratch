#!/bin/bash
tail -1 /root/autodl-tmp/corpus-knowledge-cpt/_enc_build/logs/wiki_s1.log
PID=$(ps -eo pid,args | grep '[w]iki_stage1.py' | awk 'NR==1{print $1}')
echo "PID=$PID"
if [ -n "$PID" ]; then
  ls -l /proc/$PID/fd 2>/dev/null | grep zhwiki | head -2
  FD=$(ls -l /proc/$PID/fd 2>/dev/null | grep zhwiki | sed -E 's/.* ([0-9]+) ->.*/\1/' | head -1)
  echo "FD=$FD"
  cat /proc/$PID/fdinfo/$FD 2>/dev/null | head -3
  SIZE=3473127205
  POS=$(cat /proc/$PID/fdinfo/$FD 2>/dev/null | awk '/^pos:/{print $2}')
  if [ -n "$POS" ]; then echo "progress=$POS/$SIZE"; fi
fi
date +%H:%M:%S
