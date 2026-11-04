#!/bin/bash
# 列出 corpus-v20 的 78 个 profile 与 train_tokens（用于 v21 配额映射）
set -u
/root/miniconda3/bin/python - <<'EOF'
import json
m = json.load(open('/root/autodl-tmp/corpus-v20/manifest.json', encoding='utf-8'))
prof = m['profiles']
rows = sorted(((v.get('train_tokens', 0), n) for n, v in prof.items()), reverse=True)
tot = sum(t for t, _ in rows)
print(f"共 {len(rows)} 个 profile · {tot:,} token")
for t, n in rows:
    print(f"  {n:<20}{t:>15,}{t/1e9:>8.3f}B")
EOF
