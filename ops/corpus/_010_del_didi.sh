#!/bin/bash
# 010 上：删 didi-detection（用户 m03105 授权），顺手查 k12 抽取要用的 python/pymupdf
set -u
export SSHPASS='9DiP7xBF7jVv'
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com "$@"; }
echo '=== 删前 ==='
R 'df -BG /root/autodl-tmp | tail -1'
R 'rm -rf /root/autodl-tmp/from-051/data'
echo '=== 删后 ==='
R 'df -BG /root/autodl-tmp | tail -1; ls /root/autodl-tmp/from-051/'
echo '=== python / pymupdf ==='
R '/root/miniconda3/bin/python -c "import sys; print(sys.version)"; /root/miniconda3/bin/python -c "import fitz; print(\"pymupdf\", fitz.__doc__)" 2>&1 | tail -2'
echo '=== k12 PDF 数量 ==='
R 'find /root/autodl-tmp/from-051/k12-task/pdf -name "*.pdf" | wc -l'
