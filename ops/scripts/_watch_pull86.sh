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
    #: ⚠️ 2026-11-23 修过一个握手 bug：以前只在本机（002）上 touch，
    #: 但 V10 链是在 021 上等**本机**的 /root/_base86.done，标记落错机器，V10 白等了半小时。
    #: 现在两边都留标记：002 上留证据，021 上才是真正唤醒链的那个。
    touch /root/_base86.done
    sshpass -p 'xM75ObpxcftH' ssh -o StrictHostKeyChecking=no \
      -o UserKnownHostsFile=/dev/null -p 13597 root@connect.nma1.seetacloud.com \
      "touch /root/_base86.done && echo 021-flag-ok" || echo "  ✗ 021 标记失败（需手动 touch）"
    break
  fi
  sleep 120
done
echo "===== 结束 $(date '+%F %T') ====="
