#!/bin/bash
# 051：arm8 = arm6 配方，**只把 sft_code_zh 从 2× 提到 4×**（一次只改一个变量）
set -u
PY=/root/miniconda3/bin/python
LOG=/root/autodl-tmp/train_arm8.log
: > "$LOG"
cd /root/repo || exit 1
export PYTHONPATH=/root/repo

echo "[$(date +%H:%M:%S)] 生成 arm8 数据" >> "$LOG"
$PY -u - >> "$LOG" 2>&1 <<'EOF'
import json, pathlib
D = pathlib.Path('/root/autodl-tmp/data/buckets_final4')
#: 与 arm6 完全一致，唯一差别：sft_code_zh 2× → 4×
MIX = [('sft_notes_html',1),('sft_kb_baike',1),('sft_kb_facts',1),('sft_notes',1),
       ('sft_notes_bili',1),('sft_life_kb_gen',1),('sft_recipe',1),('sft_kb_med',1),
       ('sft_kb_psy',1),('sft_code',1),('sft_code_zh',4),('sft_debug',1),
       ('sft_tool',2),('sft_safety',3),('sft_persona',4),('sft_persona_home',4),
       ('sft_creative',2)]
rows, detail = [], {}
for b, mult in MIX:
    p = D / f'{b}.jsonl'
    if not p.is_file():
        print('缺', b); continue
    got = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    detail[b] = len(got) * mult
    rows.extend(got * mult)
out = pathlib.Path('/root/autodl-tmp/data/arms8/arm8.json')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({'sft': rows}, ensure_ascii=False), encoding='utf-8')
print('arm8 条数', len(rows), '· 明细', detail)
EOF

echo "[$(date +%H:%M:%S)] 训练 8000 步" >> "$LOG"
$PY -u /root/repo/ops/train/_sft_from_ckpt_051.py \
  --init /root/autodl-tmp/ckpt_base/M500L_S16.pt \
  --sft /root/autodl-tmp/data/arms8/arm8.json \
  --out /root/autodl-tmp/ckpt_arms/s16_arm8.pt \
  --steps 8000 --batch 8 --seq 512 --lr 6e-6 --warmup 200 --log-every 500 >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 训练结束（退出码 $?）" >> "$LOG"

echo "[$(date +%H:%M:%S)] 新卷 299 题" >> "$LOG"
$PY -u ops/_bench_pt_run.py --ckpt /root/autodl-tmp/ckpt_arms/s16_arm8.pt \
  --bench docs/bench/bench300-v3.json --out /root/autodl-tmp/v3_runs/s16_arm8.jsonl \
  --device cuda >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 期末卷 118 题" >> "$LOG"
$PY -u ops/_bench_pt_run.py --ckpt /root/autodl-tmp/ckpt_arms/s16_arm8.pt \
  --bench docs/bench/bench_final.json --out /root/autodl-tmp/final_runs2/s16_arm8.jsonl \
  --device cuda >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 30 个端到端任务" >> "$LOG"
$PY -u ops/eval/_agent_shell.py --ckpt /root/autodl-tmp/ckpt_arms/s16_arm8.pt \
  --tasks docs/bench/agent_tasks30.json >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 全部结束" >> "$LOG"
