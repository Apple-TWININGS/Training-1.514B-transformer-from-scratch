#!/bin/bash
# 里程碑快照（codetool run）：220,000 到达后复制 ckpt，不打断训练。
# 2026-12-15 修复：原脚本盯 ${HOME}/_a3_full_anneal.log（12-11 死日志），220k 不会触发；
# 现改盯当前日志 ${HOME}/_a3_codetool.log，并等下一次存盘后再复制（避免拷到旧 latest）。
CK=${CKPT_DIR}/ckpt_a3/latest.pt
LOG=${HOME}/_a3_codetool.log
for m in 220000; do
  while true; do
    step=$(grep -aoE '^  step [0-9]+' "$LOG" | tail -1 | awk '{print $2}')
    [ -z "$step" ] && { sleep 60; continue; }
    if [ "$step" -ge "$m" ]; then
      if [ -f ${HOME}/_snap_$m.done ]; then break; fi
      t0=$(stat -c %Y "$CK" 2>/dev/null || echo 0)
      while [ "$(stat -c %Y "$CK" 2>/dev/null || echo 0)" -le "$t0" ]; do sleep 30; done
      cp "$CK" ${CKPT_DIR}/ckpt_a3/snap_step${m}_latest.pt 2>/dev/null
      echo "snapshot $m at $(date +%H:%M) step=$step" >> ${HOME}/_a3_snap.log
      touch ${HOME}/_snap_$m.done
      break
    fi
    sleep 60
  done
done
echo SNAP_ALL_DONE >> ${HOME}/_a3_snap.log
