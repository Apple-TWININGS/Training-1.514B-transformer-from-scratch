#!/bin/bash
set -u
echo '=== report.json ==='
${HOME}/miniconda3/bin/python - <<'PY'
import json, pathlib
p = pathlib.Path('${HOME}/qscore_pilot')
rep = json.loads((p/'report.json').read_text())
def show(d, ind=0):
    for k, v in d.items():
        if isinstance(v, dict):
            print(' '*ind + f'{k}:')
            show(v, ind+2)
        elif isinstance(v, list) and len(v) > 12:
            print(' '*ind + f'{k}: [{len(v)} 项] {v[:6]} …')
        else:
            print(' '*ind + f'{k}: {v}')
show(rep)
PY
echo
echo '=== samples.jsonl（每个 profile 各 2 条最低分） ==='
${HOME}/miniconda3/bin/python - <<'PY'
import json, pathlib, collections
p = pathlib.Path('${HOME}/qscore_pilot/samples.jsonl')
if p.exists():
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    print('samples 行数', len(rows), '示例键', list(rows[0]))
    by = collections.defaultdict(list)
    for r in rows:
        by[r.get('profile','?')].append(r)
    for prof, rs in by.items():
        rs = sorted(rs, key=lambda r: r.get('score', 0))
        print(f'--- {prof} 最低 {len(rs)} 条 ---')
        for r in rs[:2]:
            txt = (r.get('text') or '')[:220].replace('\n', ' ⏎ ')
            print(f"  {r.get('score'):.3f} {r.get('grade')} {r.get('n_tokens')}tok | {r.get('top_caps')} | {txt}")
PY
