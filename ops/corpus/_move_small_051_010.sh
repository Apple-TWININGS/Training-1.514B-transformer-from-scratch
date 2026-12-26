#!/bin/bash
set -u
export SSHPASS="${SSHPASS:?set SSHPASS env var}"
T=${CKPT_DIR}
OUT=${CKPT_DIR}/from-051
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> "$@"; }
R "mkdir -p $OUT"
echo '=== 010 现状 ==='; R 'df -BG ${CKPT_DIR} | tail -1'
echo '=== 010 顶层已有什么 ==='; R 'ls -d ${CKPT_DIR}/*/ 2>/dev/null | head -20'
for d in hf fenv tok; do
  [ -e "$T/$d" ] || continue
  echo "--- $d ($(du -sh $T/$d | cut -f1)) ---"
  rsync -a --ignore-existing -e "sshpass -e ssh -o StrictHostKeyChecking=no -p 56236" "$T/$d" "root@<TRAIN_HOST>:$OUT/" 2>&1 | tail -2
  A=$(du -sb "$T/$d" | cut -f1); B=$(R "du -sb $OUT/$d 2>/dev/null | cut -f1" | tr -d '\r')
  echo "    051 $A · 010 $B"
done
echo '=== 010 最终 ==='; R 'df -BG ${CKPT_DIR} | tail -1'
