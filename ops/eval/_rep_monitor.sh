#!/bin/bash
# 复读率自驱动监控（节奏：前 20% 每 2%，另加 5%；之后每 5%）
# 每个进度点跑一次 ops/eval/rep_check.py，结果落 ${HOME}/monitor/rep/pct_XX.json，标记防重复。
# 注意：本文件必须是 LF + UTF-8 无 BOM。不要用 PowerShell 的 Set-Content 改它
#      （会加 BOM + CRLF，bash 直接挂；中文还会被写成乱码）。
set -u
PY=${HOME}/miniconda3/bin/python
OUT=${CKPT_DIR}/ckpt_31b_v2
DIR=${HOME}/monitor/rep
LOG=${HOME}/_rep_monitor.log
TOTAL=183105   #: 2026-11-24 修：183,105 步（36B token）计划；旧值 1,261,393 属 31B 计划
mkdir -p "$DIR"

say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

#: 前 20% 每 2%（另加 5% 一个点），之后每 5%
PCTS="04 05 06 08 10 12 14 16 18 20 25 30 35 40 45 50 55 60 65 70 75 80 85 90 95 100"

say "监控启动 · 总步数 $TOTAL · 前20%每2%(含5%)，之后每5%"
#: 2% 基线已手动跑过（step 26000）
[ -f "$DIR/pct_02.json" ] && date '+%F %T' > "$DIR/done_pct_02"

prev_step=0
stall=0

while true; do
  step=0
  if [ -s "$OUT/log.jsonl" ]; then
    step=$(tail -n 1 "$OUT/log.jsonl" 2>/dev/null \
           | "$PY" -c 'import json,sys
try: print(int(json.loads(sys.stdin.read())["step"]))
except Exception: print(0)' 2>/dev/null || echo 0)
  fi
  #: 心跳：让「监控还活着」可被外部检查 —— 一个静默死掉的监控比没有更危险
  echo "$(date '+%F %T') step=$step stall=$stall" > "$DIR/.heartbeat"
  #: 停滞检测：连续两轮（约 20 分钟）step 没推进 → 记 STALL
  #: 正常一步约 1.2 秒、存盘最长 17 秒，20 分钟不动必然是异常
  if [ "${step:-0}" -gt 0 ] && [ "${step:-0}" -eq "${prev_step:-0}" ]; then
    stall=$(( stall + 1 ))
    [ "$stall" -ge 2 ] && say "STALL: step 连续 $stall 轮未推进（当前 $step）"
  else
    stall=0
  fi
  prev_step=$step
  if [ "${step:-0}" -gt 0 ]; then
    for pct in $PCTS; do
      #: 必须写 10#$pct —— 否则 08/09 会被 bash 当八进制而报 "value too great for base"
      want=$(( TOTAL * 10#$pct / 100 ))
      marker="$DIR/done_pct_$pct"
      if [ "$step" -ge "$want" ] && [ ! -f "$marker" ]; then
        say "step=$step >= ${pct}% ($want) -> 跑复读体检"
        if ( cd ${HOME}/repo && "$PY" ops/eval/rep_check.py \
               --out "$DIR" --tag "pct_$pct" --device cpu --n 12 --max-new 32 --samples 3 >> "$LOG" 2>&1 ); then
          date '+%F %T' > "$marker"
          #: 从 pct_*.json 重建 trend.csv（带上 profile 列，便于同 profile 比较）
          "$PY" ${HOME}/repo/ops/eval/_rebuild_trend.py >> "$LOG" 2>&1 || true
          say "pct_$pct 完成"
        else
          say "pct_$pct 失败（10 分钟后重试）"
        fi
      fi
    done
  fi
  sleep 600
done
