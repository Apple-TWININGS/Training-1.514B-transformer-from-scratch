#!/bin/bash
for i in $(seq 1 55); do
  grep -q 'ALL DONE' ${HOME}/_dl_extras.log 2>/dev/null && break
  sleep 10
done
echo "===DLTAIL"
tail -4 ${HOME}/_dl_extras.log
echo "===SIZES"
du -sh ${CKPT_DIR}/extras/* 2>/dev/null
if grep -q 'ALL DONE' ${HOME}/_dl_extras.log 2>/dev/null; then
  cd ${HOME}/repo && setsid nohup ${HOME}/miniconda3/bin/python ops/corpus/_build_v2_extras.py > ${HOME}/_build_extras.log 2>&1 < /dev/null &
  echo BUILDER_LAUNCHED
else
  echo DL_NOT_DONE
fi
