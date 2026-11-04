#!/bin/bash
# 051 → 010 搬运（分批 rsync --ignore-existing；010 上已有的同名文件跳过）
# 上一版失败原因：mkdir 只建在了 051 本地，远端 from-051 不存在 → rsync Receiver mkdir 失败(code 11)。
set -u
DST_H=connect.nma1.seetacloud.com
DST_P=56236
DST_U=root
export SSHPASS='9DiP7xBF7jVv'
T=/root/autodl-tmp
OUT=/root/autodl-tmp/from-051
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p $DST_P $DST_U@$DST_H "$@"; }

R "mkdir -p $OUT"
echo '=== 010 开工前 ==='
R 'df -BG /root/autodl-tmp | tail -1'

for d in data _lesson9 k12-task _round posttrain-sft-notes posttrain \
         posttrain-classics posttrain-classics2 sft-bulk sft-lr15 sft-eos sft-eos-a15 \
         repeat-cpt baseline-smoke hf fenv tok Training-a-transformer-from-scratch corpus-md; do
  [ -e "$T/$d" ] || continue
  FREE=$(R "df --output=avail -BG /root/autodl-tmp | tail -1" | tr -dc '0-9')
  SZ=$(du -sm "$T/$d" | cut -f1)
  if [ "$FREE" -lt $((SZ/1024+5)) ]; then
    echo "!! 跳过 $d (需要 $((SZ/1024))G，010 只剩 ${FREE}G)"
    continue
  fi
  echo "--- $d ($(du -sh $T/$d | cut -f1)) ---"
  rsync -a --ignore-existing -e "sshpass -e ssh -o StrictHostKeyChecking=no -p $DST_P" \
    "$T/$d" "$DST_U@$DST_H:$OUT/" 2>&1 | tail -3
  echo "    完成 $(date +%H:%M:%S)"
done

echo '=== 010 结果 ==='
R "df -BG /root/autodl-tmp | tail -1; du -sh $OUT/* 2>/dev/null | sort -hr | head -25"
echo '=== 051 现状 ==='
df -BG $T | tail -1
