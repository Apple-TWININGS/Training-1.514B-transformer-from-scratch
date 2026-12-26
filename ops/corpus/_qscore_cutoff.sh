#!/bin/bash
set -u
echo '=== docs.jsonl 一行 ==='
head -1 ${HOME}/qscore_pilot/docs.jsonl
echo '=== 行数 ==='
wc -l ${HOME}/qscore_pilot/docs.jsonl
echo '=== 按分数阈值的累计 token 占比（全 pilot 池） ==='
${HOME}/miniconda3/bin/python - <<'PY'
import json, pathlib
rows = [json.loads(l) for l in pathlib.Path('${HOME}/qscore_pilot/docs.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
print('字段', list(rows[0]))
tot = sum(r.get('n', r.get('n_tokens', 0)) or 0 for r in rows)
print(f'总 token {tot:,} · 文档 {len(rows):,}')
for t in (0.95, 0.94, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30):
    drop_tok = sum((r.get('n') or r.get('n_tokens') or 0) for r in rows if (r.get('q') or r.get('score') or 0) < t)
    drop_doc = sum(1 for r in rows if (r.get('q') or r.get('score') or 0) < t)
    print(f'  阈值 {t:.2f}: 淘汰 {drop_doc:7,} 篇（{drop_doc/len(rows):6.2%}）· {drop_tok:12,} token（{drop_tok/max(tot,1):6.2%}）')
PY
