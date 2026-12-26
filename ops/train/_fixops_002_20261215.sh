#!/bin/bash
# 2026-12-15 审计「需处理」1/2/3 修复（002 上执行；不改训练、不重启训练）
set -u
cp ${HOME}/_guard_night_v4.sh ${HOME}/_guard_night_v5.sh
chmod +x ${HOME}/_a3_snap_watch.sh ${HOME}/_cold_catchup.sh ${HOME}/_guard_night_v5.sh

# ① gnorm 扫描状态：运行中的旧 v4 读到数字即可恢复正常；同时启动修复版 v5
printf '217430\n' > ${HOME}/_guard_gnorm_step
printf 'ALERT gnorm-spike step=217430 gnorm=882.72 %s (backfilled; guard state fixed)\n' "$(date '+%F %T')" >> ${HOME}/_ct_ALERT
pkill -f '${HOME}/_guard_night_v4.sh' 2>/dev/null
sleep 1
setsid nohup bash ${HOME}/_guard_night_v5.sh > ${HOME}/_guard_night_v5.out 2>&1 < /dev/null &

# ③ 里程碑快照：旧 watcher 盯着 12-11 死日志，换成盯 _a3_codetool.log 的版本
pkill -f '${HOME}/_a3_snap_watch.sh' 2>/dev/null
sleep 1
setsid nohup bash ${HOME}/_a3_snap_watch.sh > ${HOME}/_a3_snap_watch.out 2>&1 < /dev/null &

# ② 049 冷备补齐：稳定快照 step 217,500（.new → md5 校验 → mv），非阻塞
setsid nohup bash ${HOME}/_cold_catchup.sh > ${HOME}/_cold_catchup.out 2>&1 < /dev/null &

sleep 3
echo '--- procs ---'
pgrep -af '_guard_night|_a3_snap_watch|_cold_catchup|_cold_rsync' | grep -v grep
echo '--- state ---'
cat ${HOME}/_guard_gnorm_step
echo '--- alert tail ---'
tail -3 ${HOME}/_ct_ALERT
echo '--- step ---'
grep -aE '^  step ' ${HOME}/_a3_codetool.log | tail -1 | sed 's/[^[:print:]]//g'
