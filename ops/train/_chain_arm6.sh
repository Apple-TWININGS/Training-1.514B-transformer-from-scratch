#!/bin/bash
# 051：准备 arm6 数据并开跑（去掉胡言乱语的 best 臂，腾空间）
set -u
PY=/root/miniconda3/bin/python
LOG=/root/autodl-tmp/train_arm6.log
: > "$LOG"
cd /root/repo || exit 1
export PYTHONPATH=/root/repo

echo "[$(date +%H:%M:%S)] 删除胡言乱语的 best_arm*.pt" >> "$LOG"
rm -f /root/autodl-tmp/ckpt_arms/best_arm*.pt
ls /root/autodl-tmp/ckpt_arms/ >> "$LOG" 2>&1

echo "[$(date +%H:%M:%S)] 解包 buckets_final4" >> "$LOG"
rm -rf /root/autodl-tmp/data/buckets_final4
tar -xzf /root/_buckets_final4.tgz -C /root/autodl-tmp/data >> "$LOG" 2>&1
ls /root/autodl-tmp/data/buckets_final4 | wc -l >> "$LOG"

echo "[$(date +%H:%M:%S)] 生成 arm6 数据" >> "$LOG"
$PY -u - >> "$LOG" 2>&1 <<'EOF'
import json, pathlib
D = pathlib.Path('/root/autodl-tmp/data/buckets_final4')
MIX = [('sft_notes_html',1),('sft_kb_baike',1),('sft_kb_facts',1),('sft_notes',1),
       ('sft_notes_bili',1),('sft_life_kb_gen',1),('sft_recipe',1),('sft_kb_med',1),
       ('sft_kb_psy',1),('sft_code',1),('sft_code_zh',2),('sft_debug',1),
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
out = pathlib.Path('/root/autodl-tmp/data/arms6/arm6.json')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({'sft': rows}, ensure_ascii=False), encoding='utf-8')
print('arm6 条数', len(rows), '· 明细', detail)
EOF

echo "[$(date +%H:%M:%S)] 用 S16 基座跑 8000 步" >> "$LOG"
$PY -u /root/repo/ops/train/_sft_from_ckpt_051.py \
  --init /root/autodl-tmp/ckpt_base/M500L_S16.pt \
  --sft /root/autodl-tmp/data/arms6/arm6.json \
  --out /root/autodl-tmp/ckpt_arms/s16_arm6.pt \
  --steps 8000 --batch 8 --seq 512 --lr 6e-6 --warmup 200 --log-every 500 >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] arm6 训练结束（退出码 $?）" >> "$LOG"

echo "[$(date +%H:%M:%S)] arm6 跑 300 题" >> "$LOG"
bash /root/repo/ops/eval/_bench_arms_051.sh >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] 全部结束" >> "$LOG"
