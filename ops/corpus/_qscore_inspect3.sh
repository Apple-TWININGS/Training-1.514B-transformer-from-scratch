#!/bin/bash
set -u
${HOME}/miniconda3/bin/python - <<'PY'
import json, pathlib
p = pathlib.Path('${HOME}/qscore_pilot')
rows = [json.loads(l) for l in (p/'samples.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
print('=== 原始一行 ===')
print(json.dumps(rows[0], ensure_ascii=False)[:600])
print('\n=== 分数最低 10 条 ===')
rows.sort(key=lambda r: float(r.get('q') or 1))
for r in rows[:10]:
    t = (r.get('t') or '')[:180].replace('\n', ' ⏎ ')
    print(f"  [{r.get('p')}] q={r.get('q')} | {t}")
print('\n=== C 档中间 5 条 ===')
c = [r for r in rows if 0.4 <= float(r.get('q') or 0) <= 0.75]
for r in c[:5]:
    t = (r.get('t') or '')[:180].replace('\n', ' ⏎ ')
    print(f"  [{r.get('p')}] q={r.get('q')} | {t}")
PY
