#!/bin/bash
# 复读率自驱动监控（节奏：前 20% 每 2%，之后每 5%）
# 每个进度点跑一次 ops/eval/rep_check.py，结果落 /root/monitor/rep/pct_XX.json，标记防重复。
set -u
PY=/root/miniconda3/bin/python
OUT=/root/autodl-tmp/ckpt_31b_v2
DIR=/root/monitor/rep
LOG=/root/_rep_monitor.log
TOTAL=1261393
mkdir -p "$DIR"

say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

#: 前 20% 每 2%，之后每 5%
PCTS="04 06 08 10 12 14 16 18 20 25 30 35 40 45 50 55 60 65 70 75 80 85 90 95 100"

say "监控启动 · 总步数 $TOTAL · 前20%每2%，之后每5%"
#: 2% 基线已手动跑过（step 26000）
[ -f "$DIR/pct_02.json" ] && date '+%F %T' > "$DIR/done_pct_02"

while true; do
  step=0
  if [ -s "$OUT/log.jsonl" ]; then
    step=$(tail -n 1 "$OUT/log.jsonl" 2>/dev/null \
           | "$PY" -c 'import json,sys
try: print(int(json.loads(sys.stdin.read())["step"]))
except Exception: print(0)' 2>/dev/null || echo 0)
  fi
  if [ "${step:-0}" -gt 0 ]; then
    for pct in $PCTS; do
      #: 必须写 10#$pct —— 否则 08/09 会被 bash 当八进制而报 "value too great for base"
      want=$(( TOTAL * 10#$pct / 100 ))
      marker="$DIR/done_pct_$pct"
      if [ "$step" -ge "$want" ] && [ ! -f "$marker" ]; then
        say "step=$step ≥ ${pct}% ($want) → 跑复读体检"
        if ( cd /root/repo && "$PY" ops/eval/rep_check.py \
               --out "$DIR" --tag "pct_$pct" >> "$LOG" 2>&1 ); then
          date '+%F %T' > "$marker"
          say "pct_$pct 完成"
        else
          say "pct_$pct 失败（10 分钟后重试）"
        fi
      fi
    done
  fi
  sleep 600
done
