#!/bin/bash
# 051：等 arm7 训练完 → 用**期末卷 118 题**跑 arm5/arm6/arm7，并和历史榜单对比
set -u
PY=${HOME}/miniconda3/bin/python
LOG=${CKPT_DIR}/final_exam.log
: > "$LOG"
cd ${HOME}/repo || exit 1
export PYTHONPATH=${HOME}/repo

# 等训练进程退出（最多 40 分钟）
for i in $(seq 1 240); do
  pgrep -f "_sft_from_ckpt_051.py" > /dev/null || break
  sleep 10
done
echo "[$(date +%H:%M:%S)] 训练已结束，开始期末卷" >> "$LOG"

mkdir -p ${CKPT_DIR}/bench_final_runs
for arm in 5 6 7; do
  ck=${CKPT_DIR}/ckpt_arms/s16_arm$arm.pt
  [ -f "$ck" ] || { echo "缺 $ck" >> "$LOG"; continue; }
  echo "[$(date +%H:%M:%S)] 期末卷 arm$arm" >> "$LOG"
  $PY -u ops/_bench_pt_run.py --ckpt "$ck" --bench docs/bench/bench_final.json \
    --out "${CKPT_DIR}/bench_final_runs/s16_arm$arm.jsonl" --device cuda >> "$LOG" 2>&1
done

echo "[$(date +%H:%M:%S)] 汇总（期末卷）" >> "$LOG"
$PY -u ops/_bench_report.py ${CKPT_DIR}/bench_final_runs/*.jsonl \
  --bench docs/bench/bench_final.json --md ${CKPT_DIR}/bench_final_summary.md >> "$LOG" 2>&1

echo "[$(date +%H:%M:%S)] 历史榜单里的 final 行（对照用）" >> "$LOG"
$PY -u - >> "$LOG" 2>&1 <<'EOF'
import json, pathlib
r = json.loads(pathlib.Path('docs/bench/排行榜.json').read_text(encoding='utf-8'))
fin = r.get('final', {})
print('标题:', fin.get('title'))
rows = fin.get('rows') or []
print('历史 final 行数:', len(rows))
for row in rows[:14]:
    print('  ', json.dumps(row, ensure_ascii=False)[:160])
EOF
echo "[$(date +%H:%M:%S)] 全部结束" >> "$LOG"
