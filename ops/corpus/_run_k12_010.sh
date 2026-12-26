#!/bin/bash
# 010 上跑 K12 教材抽文本（173 本，pymupdf）。不删源文件。
set -u
PY=${HOME}/miniconda3/bin/python
$PY -c 'import fitz' 2>/dev/null || {
  echo '=== 装 pymupdf ==='
  $PY -m pip install -q pymupdf 2>&1 | tail -3
}
$PY -c 'import fitz; print("pymupdf ok", fitz.__version__ if hasattr(fitz,"__version__") else "")' || { echo '装不上，退出'; exit 1; }

mkdir -p ${CKPT_DIR}/k12_out
nohup $PY -u ${HOME}/_k12_extract.py \
  --root ${CKPT_DIR}/from-051/k12-task/pdf \
  --out ${CKPT_DIR}/k12_out \
  > ${HOME}/_k12_run.log 2>&1 &
echo "已启动 pid $!"
sleep 45
tail -12 ${HOME}/_k12_run.log
