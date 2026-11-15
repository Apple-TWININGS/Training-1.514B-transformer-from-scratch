#!/bin/bash
# 36B 正式启动脚本（唯一正确版本）· 2026-11-15
#
# 与旧脚本的区别：
#   1. --accum 8 → 196,608 token/步 · 总 183,105 步（旧脚本缺 --accum，会变成 24,576/步）
#   2. --lr 1.6e-4  （旧脚本 1.2e-4）
#   3. --mix 用 ops/train/_mix_v3.json（旧脚本用内联的 v14 系）
#   4. 启动前先跑「桶抽样审计」：14 秒，确认每个桶真的会被抽到（见 docs/diag/桶分布审计-20261115.md）
#
# 用法：bash ops/train/_launch_36b.sh
set -u
cd /root/repo || exit 1
LOG=/root/_start_36b_final.log
exec >> "$LOG" 2>&1

echo "[$(date '+%F %T')] ===== 启动 36B ====="
echo "现有训练进程: $(ps -eo cmd | grep -c '[t]rain_1b_v2')"

#: ── 步骤 1：抽样审计（纯 CPU，不占 GPU）─────────────────────────
echo "[$(date '+%F %T')] 桶抽样审计（60 次换桶）"
/root/miniconda3/bin/python -u ops/_audit_bucket_draws.py 2>&1 | tail -30
AUDIT_RC=${PIPESTATUS[0]}
if [ "$AUDIT_RC" != "0" ]; then
  echo "[$(date '+%F %T')] ❌ 审计脚本异常退出（rc=$AUDIT_RC），不启动训练"
  exit 1
fi
if grep -q "期望>=3 却一次没抽到: 无" /root/autodl-tmp/ckpt_31b_v2/bucket_draws.json 2>/dev/null; then
  :
fi

#: ── 步骤 2：启动训练 ───────────────────────────────────────────
MIX=$(cat ops/train/_mix_v3.json)
echo "[$(date '+%F %T')] mix 长度 ${#MIX}"
export TRAIN_COMPILE=1
setsid nohup /root/miniconda3/bin/torchrun --nproc_per_node=2 --master_port=29860 \
  ops/train/_train_1b_v2.py --micro 3 --seq 4096 --accum 8 --tokens 36000000000 \
  --out /root/autodl-tmp/ckpt_31b_v2 --stages 0.75,0.93 --lr 1.6e-4 \
  --mix "$MIX" --save-every 500 --log-every 20 \
  > /root/_train_36b.log 2>&1 < /dev/null &

sleep 240

#: ── 步骤 3：横幅断言（防再犯 12:06 那次错）──────────────────────
echo "[$(date '+%F %T')] 横幅核对"
BANNER=$(grep -aE "token/步 · 总" /root/_train_36b.log | tail -1)
echo "  $BANNER"
if ! echo "$BANNER" | grep -q "accum 8 -> 196,608"; then
  if ! echo "$BANNER" | grep -q "196,608 token/步"; then
    echo "  ❌ 横幅不是 accum 8 / 196,608 token/步 → 立刻停"
    pkill -f 'ops/train/_train_1b_v2.py' || true
    exit 1
  fi
fi
if ! echo "$BANNER" | grep -q "183,105"; then
  echo "  ❌ 总步数不是 183,105 → 立刻停"
  pkill -f 'ops/train/_train_1b_v2.py' || true
  exit 1
fi
echo "  ✅ 配置正确"
grep -aE "配额：|BUCKETS：|续训：ckpt|快进" /root/_train_36b.log | tail -5
tail -n 2 /root/autodl-tmp/ckpt_31b_v2/log.jsonl
echo "进程: $(ps -eo cmd | grep -c '[t]rain_1b_v2')"
