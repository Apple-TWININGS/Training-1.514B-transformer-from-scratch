#!/bin/bash
# 002：续跑 100% 质量分扫描（35 个 profile，已完成 31 个），并汇报缺口
set -u
PY=${HOME}/miniconda3/bin/python
LOG=${HOME}/qfull/_driver.log
echo '== 已完成 =='
ls -1 ${HOME}/qfull | grep -v '^_' | while read -r d; do
  [ -f "${HOME}/qfull/$d/report.json" ] && echo "  $d"
done | wc -l
echo '== 缺失（未完成）=='
$PY - <<'EOF'
import json, pathlib
root = pathlib.Path('${CKPT_DIR}/corpus-v20')
out = pathlib.Path('${HOME}/qfull')
prefixes = ("skypile_", "zh_extra", "news", "md_news", "forum", "ic2_news", "za__", "zn__")
m = json.load(open(root / 'manifest.json', encoding='utf-8'))
prof = m.get('profiles') or m
names = sorted(n for n in prof if n.startswith(prefixes))
missing = [n for n in names if not (out / n / 'report.json').is_file()]
print(f'  共 {len(names)} 个 profile，缺 {len(missing)}：{missing}')
EOF
echo '== 启动（setsid 脱离会话）=='
cd ${HOME}
setsid nohup $PY -u ${HOME}/_qscore_full.py >> "$LOG" 2>&1 < /dev/null &
echo "pid $!"
sleep 20
tail -4 "$LOG"
