#!/bin/bash
set -u
cd ${CKPT_DIR}/_v10work
{
  echo "===== v9 pairs ====="
  ${HOME}/miniconda3/bin/python -u code/resid.py pairs ${CKPT_DIR}/corpus-v9  ${CKPT_DIR}/_v10work/fpv9  ${CKPT_DIR}/_v10work/resid_v9.json
  echo "===== v10 fingerprints (28 za/zn) ====="
  ${HOME}/miniconda3/bin/python -u code/resid.py fp    ${CKPT_DIR}/corpus-v10 ${CKPT_DIR}/_v10work/fpv10
  echo "===== v10 pairs ====="
  ${HOME}/miniconda3/bin/python -u code/resid.py pairs ${CKPT_DIR}/corpus-v10 ${CKPT_DIR}/_v10work/fpv10 ${CKPT_DIR}/_v10work/resid_v10.json
  echo "===== ALL DONE ====="
} > resid.log 2>&1 &
echo "PID=$!  log=${CKPT_DIR}/_v10work/resid.log"
sleep 5
head -3 resid.log
