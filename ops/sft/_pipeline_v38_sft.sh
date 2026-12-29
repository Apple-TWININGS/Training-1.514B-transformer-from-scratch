#!/bin/bash
# V38 multi-expert data SFT arm ("V38_multitask"): start after the V38 soup
# screen finishes.  Domain rows are sampled from the V31 knowledge/fmt, V32
# agent+code, V33 MT, V34/V28 English and V31 math/logic mixes; 28% SFT-10.2
# replay.  Trained from SFT-10.2, lr 3e-7, 1200 steps, evaluate 610-v3.
set -u
LOG=/root/_dl/v38_sft.log
exec >> "$LOG" 2>&1
echo "=== v38 sft queue start $(date '+%F %T') ==="
cd /root/repo || exit 1
PY=/root/miniconda3/bin/python
G=/root/autodl-tmp/quality_new_experts
EV=/root/autodl-tmp/eval
MIX=$G/v38_multitask_mix.jsonl
CKPT=$G/reasoning_v38_multitask.pt

t0=$(date +%s)
while ! grep -q 'V38_MERGE_DONE' /root/_dl/v38_merge.log 2>/dev/null; do
  now=$(date +%s); if [ $((now - t0)) -gt 10800 ]; then echo "wait timeout"; exit 1; fi
  sleep 20
done
echo "[$(date '+%H:%M:%S')] soup queue done; waiting for v25 patch marker"
t1=$(date +%s)
while [ ! -f /root/_dl/v25_patch_done ]; do
  now=$(date +%s); if [ $((now - t1)) -gt 3600 ]; then echo "patch wait timeout"; exit 1; fi
  sleep 20
done
echo "[$(date '+%H:%M:%S')] v25 patch done; building data mix"
if [ ! -s "$MIX" ]; then
  "$PY" -u ops/sft/_build_v38_multitask_mix.py --out "$MIX"
  echo "[$(date '+%H:%M:%S')] mix rc=$?"
fi
wc -l "$MIX"

echo "[$(date '+%H:%M:%S')] v38_multitask train start"
"$PY" -u ops/train/_sft_from_ckpt_051.py --init /root/autodl-tmp/ckpt_sft_v102_full.pt \
  --sft "$MIX" --out "$CKPT" \
  --steps 1200 --pack 1 --batch 1 --seq 4096 --lr 3e-7 --warmup 80 \
  --log-every 100 --save-every 1200 --no-replacement --seed 1337 > /root/_dl/train_v38_multitask.log 2>&1
echo "[$(date '+%H:%M:%S')] train rc=$?"
if [ -f "$CKPT" ]; then
  "$PY" -u ops/eval/_board610_run.py --ckpt "$CKPT" --out $EV/board/v38_multitask_610v3.jsonl --bench-version v3
  echo "[$(date '+%H:%M:%S')] 610v3 run rc=$?"
  "$PY" -u ops/eval/_board610_score.py --answers $EV/board/v38_multitask_610v3.jsonl --name v38_multitask_v3 --repo . --bench-version v3 > $EV/board/v38_multitask_610v3_score.json
  echo "[$(date '+%H:%M:%S')] 610v3 score rc=$?"
fi
echo "V38_SFT_DONE $(date '+%F %T')"
