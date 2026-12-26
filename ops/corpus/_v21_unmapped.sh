#!/bin/bash
# 列出还没归桶的 profile（体积小的杂项）
set -u
${HOME}/miniconda3/bin/python - <<'EOF'
import json
p = json.load(open('${HOME}/v21/v21_profiles.json', encoding='utf-8'))
un = sorted(((v.get('v20_tokens') or 0, n) for n, v in p.items() if not v.get('bucket')), reverse=True)
print(f"未归桶 {len(un)} 个，合计 {sum(t for t,_ in un)/1e6:.1f}M token")
for t, n in un:
    print(f"  {n:<22}{t:>13,}")
EOF
