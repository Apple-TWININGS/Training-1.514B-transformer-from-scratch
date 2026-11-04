#!/bin/bash
# 看 corpus-v20 manifest 的结构（决定配额表怎么取「全量 token」）
set -u
/root/miniconda3/bin/python - <<'EOF'
import json, pathlib
m = json.load(open('/root/autodl-tmp/corpus-v20/manifest.json', encoding='utf-8'))
print('顶层键:', list(m)[:12])
prof = m.get('profiles') or m
print('profiles 类型:', type(prof).__name__, '数量:', len(prof))
k = list(prof)[0]
print('样例键:', k)
print('样例值:', json.dumps(prof[k], ensure_ascii=False)[:300])
tot = 0
rows = []
for name, v in prof.items():
    if isinstance(v, dict):
        t = v.get('tokens') or v.get('tok') or v.get('n_tokens') or 0
    else:
        t = 0
    rows.append((t, name))
print('有 token 字段的 profile:', sum(1 for t, _ in rows if t))
for t, n in sorted(rows, reverse=True)[:12]:
    print(f'  {n:<18}{t:>15,}')
EOF
