#!/bin/bash
# 010 上：删 didi-detection（用户 m03105 授权），顺手查 k12 抽取要用的 python/pymupdf
set -u
export SSHPASS="${SSHPASS:?set SSHPASS env var}"
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> "$@"; }
echo '=== 删前 ==='
R 'df -BG ${CKPT_DIR} | tail -1'
R 'rm -rf ${CKPT_DIR}/from-051/data'
echo '=== 删后 ==='
R 'df -BG ${CKPT_DIR} | tail -1; ls ${CKPT_DIR}/from-051/'
echo '=== python / pymupdf ==='
R '${HOME}/miniconda3/bin/python -c "import sys; print(sys.version)"; ${HOME}/miniconda3/bin/python -c "import fitz; print(\"pymupdf\", fitz.__doc__)" 2>&1 | tail -2'
echo '=== k12 PDF 数量 ==='
R 'find ${CKPT_DIR}/from-051/k12-task/pdf -name "*.pdf" | wc -l'
