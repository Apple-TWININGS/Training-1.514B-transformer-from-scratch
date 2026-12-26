#!/bin/bash
set -u
${HOME}/miniconda3/bin/python - <<'PY'
import json, pathlib, collections
p = pathlib.Path('${HOME}/qscore_pilot')
rep = json.loads((p/'report.json').read_text())
print('=== 每个 profile 的分档 ===')
for prof, v in rep.get('per_profile', {}).items():
    b = v.get('buckets', {})
    tot = sum(b.values()) or 1
    print(f"  {prof:16s} docs {v['docs']:7,} tok {v['tok']:12,}  A {b.get('A',0)/tot:6.2%} B {b.get('B',0)/tot:6.2%} C {b.get('C',0)/tot:6.2%} D {b.get('D',0)/tot:6.2%}")
print('\n=== 分位 ===')
print(rep.get('quantiles'))
print('\n=== 最低分的 12 条（看真长什么样） ===')
rows = [json.loads(l) for l in (p/'samples.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
print('keys', list(rows[0]))
def sc(r):
    for k in ('s', 'score'):
        if r.get(k) is not None: return float(r[k])
    return 1.0
rows.sort(key=sc)
for r in rows[:12]:
    t = (r.get('t') or '')[:200].replace('\n', ' ⏎ ')
    print(f"  [{r.get('p')}] s={sc(r):.3f} {r.get('o')} | {t}")
PY
