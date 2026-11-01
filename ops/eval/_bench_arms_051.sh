#!/bin/bash
# 051：训练队列跑完后，用**现成的题**逐题复现排行榜，比新旧分数。
#
# 题目与判据都是仓库里现成的：
#   docs/bench/bench200.json   300 题（id/dim/cls/q/want/check/max_tok/src）
#   docs/bench/排行榜.json      历史分数（midterm/final/unified/unified2）
# 跑分器：ops/_bench_pt_run.py（贪心 temp0·禁 3-gram·EOS 停·上限 256，与网页同口径）
# 汇总：ops/_bench_report.py
set -u
PY=/root/miniconda3/bin/python
cd /root/repo || exit 1
export PYTHONPATH=/root/repo
OUT=/root/autodl-tmp/bench_runs
LOG=/root/autodl-tmp/bench_arms.log
mkdir -p "$OUT"
: > "$LOG"

shopt -s nullglob
CKPTS=(/root/autodl-tmp/ckpt_arms/best_arm*.pt /root/autodl-tmp/ckpt_arms/s16_arm*.pt)
if [ ${#CKPTS[@]} -eq 0 ]; then
  echo "还没有训好的臂，退出" >> "$LOG"
  exit 0
fi

for c in "${CKPTS[@]}"; do
  name=$(basename "$c" .pt)
  [ -f "$OUT/$name.jsonl" ] && { echo "[$(date +%H:%M:%S)] $name 已有跑分，跳过" >> "$LOG"; continue; }
  echo "[$(date +%H:%M:%S)] ==== 跑分 $name ====" >> "$LOG"
  timeout 5400 $PY -u /root/repo/ops/_bench_pt_run.py \
    --ckpt "$c" --bench /root/repo/docs/bench/bench200.json \
    --out "$OUT/$name.jsonl" --device cuda >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] $name 退出码 $? · $(wc -l < "$OUT/$name.jsonl" 2>/dev/null || echo 0) 条" >> "$LOG"
done

echo "[$(date +%H:%M:%S)] ==== 汇总 ====" >> "$LOG"
$PY -u /root/repo/ops/_bench_report.py "${OUT}"/*.jsonl \
  --bench /root/repo/docs/bench/bench200.json \
  --md /root/autodl-tmp/bench_arms.md >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 汇总完成：/root/autodl-tmp/bench_arms.md" >> "$LOG"
