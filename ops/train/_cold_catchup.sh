#!/bin/bash
# 049 冷备补齐：把稳定快照 snap_ct_217570.pt（step 217,500）同步为 049 的 ct_latest.pt。
# 先传 .new，校验 md5 一致后再原子 mv，避免半截文件覆盖现有备份。
SRC=/root/autodl-tmp/ckpt_a3/snap_ct_217570.pt
DST=/root/autodl-tmp/cold20261212/ct_latest.pt
PW='/y7FhHTLbims'
HOST=connect.nma1.seetacloud.com
LOG=/root/_cold_rsync.log
SSHOPT='-p 45932 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null'
echo "COLD_CATCHUP start $(date '+%F %T')" >> "$LOG"
M1=$(md5sum "$SRC" | awk '{print $1}')
sshpass -p "$PW" rsync -a --partial -e "ssh $SSHOPT" "$SRC" "root@$HOST:${DST}.new" >> "$LOG" 2>&1
if [ $? -ne 0 ]; then echo "COLD_CATCHUP rsync fail $(date '+%F %T')" >> "$LOG"; exit 1; fi
M2=$(sshpass -p "$PW" ssh $SSHOPT root@$HOST "md5sum ${DST}.new" 2>/dev/null | awk '{print $1}')
if [ -n "$M2" ] && [ "$M1" = "$M2" ]; then
  sshpass -p "$PW" ssh $SSHOPT root@$HOST "mv ${DST}.new ${DST}" 2>> "$LOG"
  echo "COLD_DONE $(date '+%F %T') step=217500 md5=$M1" >> "$LOG"
else
  echo "COLD_CATCHUP md5 mismatch src=$M1 dst=$M2 $(date '+%F %T')" >> "$LOG"
fi
