#!/bin/bash
# 002：用降内存版重跑那 4 个被 SIGKILL 的 profile（逐个跑，避免叠加）
set -u
PY=${HOME}/miniconda3/bin/python
LOG=${HOME}/qfull/_driver2.log
echo '== 清掉 4 个残缺目录 =='
for p in news skypile_019 skypile_worker zh_extra; do rm -rf "${HOME}/qfull/$p"; done
ls -1 ${HOME}/qfull | grep -v '^_' | wc -l
echo '== 逐个跑（setsid 脱离会话）=='
cd ${HOME}
nohup setsid bash -c '
for p in news zh_extra skypile_019 skypile_worker; do
  echo "[$(date +%H:%M:%S)] ==== $p ===="
  ${HOME}/miniconda3/bin/python -u ${HOME}/_quality_score.py --root ${CKPT_DIR}/corpus-v20 \
    --profiles "$p" --rate 1.0 --out "${HOME}/qfull/$p" --samples 200 --no-docs-jsonl
  echo "[$(date +%H:%M:%S)] ==== $p 退出码 $? ===="
done
' >> "$LOG" 2>&1 < /dev/null &
echo "pid $!"
sleep 60
tail -6 "$LOG"
echo '== 内存峰值监控（每 2 秒记一次 cgroup 用量）=='
cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes 2>/dev/null || cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo '(读不到 cgroup)'
