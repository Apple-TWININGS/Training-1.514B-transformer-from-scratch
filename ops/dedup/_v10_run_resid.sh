#!/bin/bash
set -u
cd /root/autodl-tmp/_v10work
{
  echo "===== v9 pairs ====="
  /root/miniconda3/bin/python -u code/resid.py pairs /root/autodl-tmp/corpus-v9  /root/autodl-tmp/_v10work/fpv9  /root/autodl-tmp/_v10work/resid_v9.json
  echo "===== v10 fingerprints (28 za/zn) ====="
  /root/miniconda3/bin/python -u code/resid.py fp    /root/autodl-tmp/corpus-v10 /root/autodl-tmp/_v10work/fpv10
  echo "===== v10 pairs ====="
  /root/miniconda3/bin/python -u code/resid.py pairs /root/autodl-tmp/corpus-v10 /root/autodl-tmp/_v10work/fpv10 /root/autodl-tmp/_v10work/resid_v10.json
  echo "===== ALL DONE ====="
} > resid.log 2>&1 &
echo "PID=$!  log=/root/autodl-tmp/_v10work/resid.log"
sleep 5
head -3 resid.log
