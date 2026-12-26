#!/bin/bash
# 019 → 010 直连测速（先传一个 100MB 的样本，再决定全量）
set -u
H=<TRAIN_HOST>
P=56236
export SSHPASS="${SSHPASS:?set SSHPASS env var}"
mkdir -p ${HOME}/_mv_test
if [ ! -f ${HOME}/_mv_test/blob.bin ]; then
  head -c 104857600 /dev/urandom > ${HOME}/_mv_test/blob.bin
fi
echo '=== 目标机信息（顺便验通） ==='
sshpass -e ssh -p $P -o StrictHostKeyChecking=no -o ConnectTimeout=20 root@$H 'hostname; df -h ${CKPT_DIR} | tail -1' 2>&1 | tail -3
echo '=== 测速 100MB ==='
t0=$(date +%s)
sshpass -e rsync -a --no-compress -e "ssh -p $P -o StrictHostKeyChecking=no" ${HOME}/_mv_test/blob.bin root@$H:${CKPT_DIR}/_mv_test/ 2>&1 | tail -2
t1=$(date +%s)
echo "耗时 $((t1-t0))s"
