#!/bin/bash
set -u
${HOME}/miniconda3/bin/python - <<'PY'
import json, pathlib
rep = json.loads(pathlib.Path('${HOME}/qscore_web1pct/report.json').read_text(encoding='utf-8'))
print('顶层键:', list(rep))
for k in list(rep):
    v = rep[k]
    if isinstance(v, dict):
        print(f'  {k}: dict, 子键 {list(v)[:6]}')
    elif isinstance(v, list):
        print(f'  {k}: list[{len(v)}]')
    else:
        print(f'  {k}: {v}')
PY
