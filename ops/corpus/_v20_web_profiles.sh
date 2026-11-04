#!/bin/bash
set -u
/root/miniconda3/bin/python - <<'PY'
import json
m = json.load(open('/root/autodl-tmp/corpus-v20/manifest.json'))
prof = m.get('profiles') or {}
rows = []
for name, p in prof.items():
    if not isinstance(p, dict):
        continue
    tok = p.get('train_tokens') or 0
    sh = p.get('shards') or []
    rows.append((tok, name, len(sh) if isinstance(sh, list) else sh, str(sh)[:60]))
rows.sort(reverse=True)
print('total profiles:', len(rows))
for tok, name, nsh, s in rows:
    print(f'{name:30s} {tok:>14,d}  shards={nsh}')
PY
