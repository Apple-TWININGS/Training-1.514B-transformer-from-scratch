#!/bin/bash
# mix_v6 全流程：等长答生成 → 组数据 → 两遍事实检查 → 抽检 → SFT → 两套 610 评测
set -u
cd /root/repo
PY=/root/miniconda3-py311/bin/python3.14
S=/root/autodl-tmp/sft
O=/root/autodl-tmp/eval/board
log(){ echo "[$(date '+%F %T')] $*" | tee -a /root/_chain_v6.log; }
export DEEPSEEK_API_KEY=$(cat /root/.ds_key)

log "step0 等长答生成结束"
while pgrep -f '_gen_long_answers' >/dev/null; do sleep 60; done
while [ "$(wc -l < $S/long_regen_5k.jsonl)" -lt 3800 ]; do sleep 30; done
log "gen done: $(wc -l < $S/long_regen_5k.jsonl) rows"

log "step1 组 mix_v6"
$PY ops/sft/_build_mix_v6.py > /root/_mixv6_build.log 2>&1
tail -3 /root/_mixv6_build.log >> /root/_chain_v6.log

log "step2 两遍事实检查"
$PY ops/sft/_double_fact_check.py --sft $S/mix_v6.jsonl --out $S/mix_v6.factdouble.jsonl \
  --report /root/_double_report.json --workers 8 > /root/_double.log 2>&1
tail -2 /root/_double.log >> /root/_chain_v6.log

log "step3 事实闸门循环（>1% 修复后重检，最多 3 轮）"
$PY ops/sft/_gate_loop.py --sft $S/mix_v6.factdouble.jsonl --n 300 --max-rate 0.01 \
  --report /root/_gate_v6.json > /root/_gate_v6.log 2>&1
GATE_RC=$?
tail -6 /root/_gate_v6.log >> /root/_chain_v6.log
if [ "$GATE_RC" -ne 0 ]; then
  log "GATE FAILED (rc=$GATE_RC) — 不启动训练"
  exit 2
fi
log "GATE PASS"

log "step4 SFT 1500 步（223k 基座）"
setsid nohup env PYTHONPATH=/root/repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $PY -u ops/train/_sft_from_ckpt_051.py --init /root/autodl-tmp/ckpt_base_223.pt \
  --sft $S/mix_v6.factdouble.jsonl --out /root/autodl-tmp/ckpt_sft_v6.pt \
  --steps 1500 --batch 4 --seq 2048 --lr 1e-6 --warmup 100 --log-every 100 \
  --mix '{"long_regen":3.0,"long_answer":2.0,"short_know":0.4,"tool_aligned":1.5,"safety_reason":2.0,"code_output":1.5,"code_complete":1.5,"default":1.0}' \
  > /root/_sft_v6.log 2>&1 < /dev/null &
while true; do sz=$(stat -c%s /root/autodl-tmp/ckpt_sft_v6.pt 2>/dev/null || echo 0); [ "$sz" -gt 6000000000 ] && break; sleep 60; done
sleep 20
log "SFT done"

log "step5 评测：新臂 610 旧版 + 610-long"
$PY -u ops/eval/_board610_run.py --ckpt /root/autodl-tmp/ckpt_sft_v6.pt --out $O/v6_610.jsonl > /root/_eval610_v6.log 2>&1
$PY -u ops/eval/_board610_long_run.py --ckpt /root/autodl-tmp/ckpt_sft_v6.pt --out $O/v6_610long.jsonl > /root/_eval610long_v6.log 2>&1
echo V6_EVAL_DONE >> /root/_chain_v6.log

log "step6 基线 610-long（ctV3 / mixv5）"
$PY -u ops/eval/_board610_long_run.py --ckpt /root/autodl-tmp/ckpt_ctv3.pt --out $O/ctv3_610long.jsonl > /root/_eval610long_ctv3.log 2>&1
$PY -u ops/eval/_board610_long_run.py --ckpt /root/autodl-tmp/ckpt_sft_v5tool_223.pt --out $O/mixv5_610long.jsonl > /root/_eval610long_mixv5.log 2>&1
log "ALL DONE"
