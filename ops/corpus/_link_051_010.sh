#!/bin/bash
set -u
echo '=== 装 sshpass ==='
which sshpass || (apt-get update -qq >/dev/null 2>&1; apt-get install -y sshpass >/dev/null 2>&1; which sshpass)
echo '=== 直连 010 ==='
SSHPASS="${SSHPASS:?set SSHPASS env var}" sshpass -e ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 56236 root@<TRAIN_HOST> 'hostname; df -h ${CKPT_DIR} | tail -1; nproc' 2>&1
echo '=== 测速 100MB ==='
dd if=/dev/zero of=${HOME}/_spd.bin bs=1M count=100 status=none
time SSHPASS="${SSHPASS:?set SSHPASS env var}" sshpass -e scp -o StrictHostKeyChecking=no -P 56236 -C ${HOME}/_spd.bin root@<TRAIN_HOST>:${CKPT_DIR}/_spd.bin 2>&1 | tail -3
SSHPASS="${SSHPASS:?set SSHPASS env var}" sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> 'ls -l ${CKPT_DIR}/_spd.bin; rm -f ${CKPT_DIR}/_spd.bin' 2>&1
rm -f ${HOME}/_spd.bin
