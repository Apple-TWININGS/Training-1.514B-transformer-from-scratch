#!/bin/bash
# 051：用最新版 buckets_final4 跑 arm7（数据比 arm6 更干净），并跑 300 题 + 30 个端到端任务
set -u
PY=/root/miniconda3/bin/python
LOG=/root/autodl-tmp/train_arm7.log
: > "$LOG"
cd /root/repo || exit 1
export PYTHONPATH=/root/repo

echo "[$(date +%H:%M:%S)] 解包最新 buckets_final4" >> "$LOG"
rm -rf /root/autodl-tmp/data/buckets_final4
tar -xzf /root/_buckets_final4.tgz -C /root/autodl-tmp/data >> "$LOG" 2>&1
echo "桶数 $(ls /root/autodl-tmp/data/buckets_final4 | wc -l)" >> "$LOG"

echo "[$(date +%H:%M:%S)] 生成 arm7 数据（含 agent_loop 与 tool）" >> "$LOG"
$PY -u - >> "$LOG" 2>&1 <<'EOF'
import json, pathlib
D = pathlib.Path('/root/autodl-tmp/data/buckets_final4')
MIX = [('sft_notes_html',1),('sft_kb_baike',1),('sft_kb_facts',1),('sft_notes',1),
       ('sft_notes_bili',1),('sft_life_kb_gen',1),('sft_recipe',1),('sft_kb_med',1),
       ('sft_kb_psy',1),('sft_code',1),('sft_code_zh',2),('sft_debug',1),
       ('sft_tool',2),('sft_agent_loop',2),('sft_safety',3),
       ('sft_persona',4),('sft_persona_home',4),('sft_creative',2)]
rows, detail = [], {}
for b, mult in MIX:
    p = D / f'{b}.jsonl'
    if not p.is_file():
        print('缺', b); continue
    got = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    detail[b] = len(got) * mult
    rows.extend(got * mult)
out = pathlib.Path('/root/autodl-tmp/data/arms7/arm7.json')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({'sft': rows}, ensure_ascii=False), encoding='utf-8')
print('arm7 条数', len(rows), '· 明细', detail)
EOF

echo "[$(date +%H:%M:%S)] 训练 8000 步（S16 基座）" >> "$LOG"
$PY -u /root/repo/ops/train/_sft_from_ckpt_051.py \
  --init /root/autodl-tmp/ckpt_base/M500L_S16.pt \
  --sft /root/autodl-tmp/data/arms7/arm7.json \
  --out /root/autodl-tmp/ckpt_arms/s16_arm7.pt \
  --steps 8000 --batch 8 --seq 512 --lr 6e-6 --warmup 200 --log-every 500 >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 训练结束（退出码 $?）" >> "$LOG"

echo "[$(date +%H:%M:%S)] 300 题跑分" >> "$LOG"
$PY -u /root/repo/ops/_bench_pt_run.py --ckpt /root/autodl-tmp/ckpt_arms/s16_arm7.pt \
  --bench docs/bench/bench200.json --out /root/autodl-tmp/bench_runs/s16_arm7.jsonl \
  --device cuda >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 30 个端到端任务" >> "$LOG"
$PY -u /root/repo/ops/eval/_agent_shell.py --ckpt /root/autodl-tmp/ckpt_arms/s16_arm7.pt \
  --tasks docs/bench/agent_tasks30.json >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 全部结束" >> "$LOG"
