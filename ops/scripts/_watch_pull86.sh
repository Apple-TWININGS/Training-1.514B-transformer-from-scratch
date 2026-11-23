#!/bin/bash
# 002 侧：等到 86%（step ≥ 157471）就把 latest.pt 推到 021，命名 base86p.pt
set -u
LOG=/root/_pull86.log
exec >> "$LOG" 2>&1
echo "===== 等 86% $(date '+%F %T') ====="
TARGET=157471
for i in $(seq 1 900); do
  S=$(/root/miniconda3/bin/python - <<'PY'
import json
try:
    with open('/root/autodl-tmp/ckpt_31b_v2/log.jsonl') as f:
        for line in f:
            pass
    print(json.loads(line)['step'])
except Exception:
    print(0)
PY
)
  if [ "$S" -ge "$TARGET" ]; then
    echo "[$(date '+%F %T')] 到点了 step=$S"
    sshpass -p 'xM75ObpxcftH' rsync -a --inplace --partial \
      -e 'ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p 13597' \
      /root/autodl-tmp/ckpt_31b_v2/latest.pt \
      root@connect.nma1.seetacloud.com:/root/autodl-tmp/ckpt1p5/base86p.pt && echo "  ✓ 已传 base86p.pt (step=$S)" || echo "  ✗ rsync 失败"
    echo "$S" > /root/_base86_step.txt
    touch /root/_base86.done
    break
  fi
  sleep 120
done
echo "===== 结束 $(date '+%F %T') ====="
