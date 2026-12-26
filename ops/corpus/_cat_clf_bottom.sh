#!/bin/bash
# 看分类器打分的 bottom 样本（判断它在 web 语料里到底把什么排到最低）
PY=${HOME}/miniconda3/bin/python
$PY - <<'EOF'
import json
rows = [json.loads(l) for l in open('${HOME}/clf/score_skypile_worker/samples.jsonl', encoding='utf-8')]
bot = [r for r in rows if r['kind'] == 'bottom'][:6]
for r in bot:
    print(round(r['score'], 5), '|', ' '.join(r['text'].split())[:100])
EOF
