#!/bin/bash
# 002 体检：依赖 / 质量分全量扫描进度 / 盘
set +e
PY=/root/miniconda3/bin/python
echo "== python & deps =="
$PY -c "import sys;print('py',sys.version.split()[0])"
$PY -c "import sklearn;print('sklearn',sklearn.__version__)" 2>&1 | tail -1
$PY -c "import numpy;print('numpy',numpy.__version__)" 2>&1 | tail -1
$PY -c "import tokenizers;print('tokenizers',tokenizers.__version__)" 2>&1 | tail -1
echo "== corpus v20 =="
ls -d /root/autodl-tmp/corpus-v20 2>/dev/null && du -sh /root/autodl-tmp/corpus-v20 2>/dev/null
echo "== qfull progress =="
ls -1 /root/qfull 2>/dev/null | head -40
for d in /root/qfull/*/; do
  [ -f "$d/report.json" ] && echo "done $(basename $d)"
done 2>/dev/null | wc -l
echo "== qscore_web1pct =="
ls -l /root/qscore_web1pct/docs.jsonl 2>/dev/null
echo "== procs =="
pgrep -af "_quality_score|_qscore_full" | head -5
echo "== disk =="
df -h /root/autodl-tmp / | tail -3
