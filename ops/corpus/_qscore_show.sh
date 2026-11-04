#!/bin/bash
set -u
echo '=== 产物目录 ==='
ls -la /root/_qv* /root/_qscore* 2>/dev/null | head -30
echo '=== report.json ==='
for f in $(ls -d /root/_q*score* /root/_qv* 2>/dev/null); do
  if [ -f "$f/report.json" ]; then echo "--- $f/report.json"; head -c 4000 "$f/report.json"; echo; fi
done
