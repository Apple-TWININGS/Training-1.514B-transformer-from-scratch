#!/bin/bash
# 002：核对 35 个 profile 的报告 + 跑 v21 finalize（字节校验 + 写 manifest）
set -u
PY=${HOME}/miniconda3/bin/python
echo '== 缺 report 的 profile =='
$PY - <<'EOF'
import json, pathlib
root = pathlib.Path('${CKPT_DIR}/corpus-v20')
out = pathlib.Path('${HOME}/qfull')
prefixes = ("skypile_", "zh_extra", "news", "md_news", "forum", "ic2_news", "za__", "zn__")
m = json.load(open(root / 'manifest.json', encoding='utf-8'))
names = sorted(n for n in (m.get('profiles') or m) if n.startswith(prefixes))
miss = [n for n in names if not (out / n / 'report.json').is_file()]
print(f'  共 {len(names)}，缺 {len(miss)}: {miss}')
EOF
echo '== v21 finalize =='
$PY -u ${HOME}/_v21_finalize.py
echo '== 目录 =='
ls -l ${CKPT_DIR}/corpus-v21/ 2>/dev/null
du -sh ${CKPT_DIR}/corpus-v21/* 2>/dev/null
