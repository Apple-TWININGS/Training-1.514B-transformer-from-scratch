#!/bin/bash
# 守夜人 v4：非阻塞冷备 + gnorm 尖峰扫描（每 30 分钟）
LOG=/root/_a3_codetool.log
MON=/root/_ct_monitor.log
ALERT=/root/_ct_ALERT
SNAPDIR=/root/autodl-tmp/ckpt_a3
PY=/root/miniconda3/bin/python
STATE=/root/_guard_gnorm_step
touch "$MON" "$ALERT" "$STATE" 2>/dev/null
prev=0; idle=0; tick=0; day=0
set +e
while true; do
  tick=$((tick+1))
  STEP=0
  LINE=$(grep -aE '^  step ' "$LOG" 2>/dev/null | tail -1 | sed 's/[^[:print:]]//g')
  [ -n "$LINE" ] && STEP=$(echo "$LINE" | grep -o 'step [0-9]*' | head -1 | awk '{print $2}')
  [ -z "$STEP" ] && STEP=0
  LOSS=$(echo "$LINE" | grep -o 'loss [0-9.]*' | head -1 | awk '{print $2}')
  GN=$(echo "$LINE" | grep -o 'gnorm [0-9.]*' | head -1 | awk '{print $2}')
  DISK=$(df -BG /root/autodl-tmp 2>/dev/null | tail -1 | awk '{print $4}' | tr -d 'G')
  [ -z "$DISK" ] && DISK=999

  if [ "$STEP" -le "$prev" ]; then idle=$((idle+1)); else idle=0; fi
  prev=$STEP
  [ "$idle" -ge 3 ] && { echo "ALERT step-stall step=$STEP $(date '+%F %T')" >> "$ALERT"; idle=0; }
  awk "BEGIN{exit !(${GN:-0}>8)}" && echo "ALERT gnorm=$GN step=$STEP $(date '+%F %T')" >> "$ALERT"
  [ "$DISK" -lt 60 ] && echo "ALERT disk=${DISK}G $(date '+%F %T')" >> "$ALERT"

  # gnorm 尖峰扫描：扫最近 400 行，超过 8 且步号大于已报 → 告警（捕获采样间隙）
  awk '/^  step /{s=$2; g=""; for(i=1;i<=NF;i++) if($i=="gnorm") g=$(i+1); if(g+0>8) print s, g}' "$LOG" 2>/dev/null | tail -5 | while read -r st gn; do
    last=$(tr -dc '0-9' < "$STATE" 2>/dev/null); last=${last:-0}
    if [ "$st" -gt "$last" ] 2>/dev/null; then
      echo "ALERT gnorm-spike step=$st gnorm=$gn $(date '+%F %T')" >> "$ALERT"
      echo "$st" > "$STATE"
    fi
  done

  if [ $((tick % 12)) -eq 0 ]; then
    $PY -c 'import torch;d=torch.load("/root/autodl-tmp/ckpt_a3/latest.pt",map_location="cpu",mmap=True,weights_only=False);print("CHECK ok step",d.get("step"),"keys",len(d["model"]))' >> "$MON" 2>> "$ALERT"
    ls -t "$SNAPDIR"/snap_ct_*.pt 2>/dev/null | tail -n +2 | while read -r f; do rm -f "$f"; done
    [ -f "$SNAPDIR/latest.pt" ] && { cp "$SNAPDIR/latest.pt" "$SNAPDIR/snap_ct_${STEP}.pt" 2>/dev/null && md5sum "$SNAPDIR/snap_ct_${STEP}.pt" >> "$MON" 2>/dev/null; }
    [ -f "$SNAPDIR/snap_anneal_start_209750.pt" ] || true
  fi

  # 冷备：仅当没有 rsync 在跑，且不在训练高峰；非阻塞（后台）
  if [ $((tick % 24)) -eq 0 ] && [ "$STEP" -gt 0 ] && ! pgrep -f 'rsync.*ct_latest' >/dev/null 2>&1; then
    setsid nohup bash -c "sshpass -p '/y7FhHTLbims' rsync -a --inplace --partial -e 'ssh -p 45932 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null' /root/autodl-tmp/ckpt_a3/latest.pt root@connect.nma1.seetacloud.com:/root/autodl-tmp/cold20261212/ct_latest.pt >> /root/_cold_rsync.log 2>&1; echo COLD_DONE \$(date '+%F %T') >> /root/_cold_rsync.log" >/dev/null 2>&1 </dev/null &
    echo "COLD_STARTED step=$STEP $(date '+%F %T')" >> "$MON"
  fi

  echo "[$(date '+%F %T')] guard step=$STEP loss=$LOSS gnorm=$GN disk=${DISK}G idle=$idle tick=$tick" >> "$MON"
  sleep 1800
done
