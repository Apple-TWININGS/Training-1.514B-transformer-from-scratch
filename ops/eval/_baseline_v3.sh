#!/bin/bash
# 051：用**新卷 bench300-v3 + 期末卷 118**双尺跑基线（S11/S10/REPAIR/S16/arm6/arm7）
set -u
PY=/root/miniconda3/bin/python
LOG=/root/autodl-tmp/baseline_v3.log
: > "$LOG"
cd /root/repo || exit 1
export PYTHONPATH=/root/repo
OUT=/root/autodl-tmp/v3_runs
FIN=/root/autodl-tmp/final_runs2
mkdir -p "$OUT" "$FIN"

echo "[$(date +%H:%M:%S)] 起点" >> "$LOG"
ls -l /root/autodl-tmp/ckpt_base/*.pt 2>/dev/null | awk '{printf "  %12d %s\n", $5, $9}' >> "$LOG"

run_one() {
  ck="$1"; name="$2"
  [ -f "$ck" ] || { echo "  缺 $name" >> "$LOG"; return; }
  sz=$(stat -c %s "$ck")
  # 500M 完整权重约 2,038,808,139 字节；336M 约 1,340,000,000
  if [ "$sz" -lt 1000000000 ]; then echo "  跳过 $name（文件不完整 $sz）" >> "$LOG"; return; fi
  echo "[$(date +%H:%M:%S)] 新卷 $name" >> "$LOG"
  $PY -u ops/_bench_pt_run.py --ckpt "$ck" --bench docs/bench/bench300-v3.json \
    --out "$OUT/$name.jsonl" --device cuda >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] 期末卷 $name" >> "$LOG"
  $PY -u ops/_bench_pt_run.py --ckpt "$ck" --bench docs/bench/bench_final.json \
    --out "$FIN/$name.jsonl" --device cuda >> "$LOG" 2>&1
}

run_one /root/autodl-tmp/ckpt_base/M500L_S11.pt    M500L_S11
run_one /root/autodl-tmp/ckpt_base/M500L_S10.pt    M500L_S10
run_one /root/autodl-tmp/ckpt_base/M500L_REPAIR.pt M500L_REPAIR
run_one /root/autodl-tmp/ckpt_base/M500L_S16.pt    M500L_S16
run_one /root/autodl-tmp/ckpt_arms/s16_arm6.pt     s16_arm6
run_one /root/autodl-tmp/ckpt_arms/s16_arm7.pt     s16_arm7
run_one /root/autodl-tmp/ckpt_base/N336_S10.pt     N336_S10

echo "[$(date +%H:%M:%S)] 汇总（新卷）" >> "$LOG"
$PY -u ops/_bench_report.py "$OUT"/*.jsonl --bench docs/bench/bench300-v3.json \
  --md /root/autodl-tmp/v3_summary.md >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 汇总（期末卷）" >> "$LOG"
$PY -u ops/_bench_report.py "$FIN"/*.jsonl --bench docs/bench/bench_final.json \
  --md /root/autodl-tmp/final_summary2.md >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 全部结束" >> "$LOG"
