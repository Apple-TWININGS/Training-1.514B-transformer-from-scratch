#!/bin/bash
# 看分类器打分报告的关键字段 + 抽样正文
PY=${HOME}/miniconda3/bin/python
$PY - <<'EOF'
import json
r = json.load(open('${HOME}/clf/score_skypile_worker/report.json'))
print('docs', r['docs'], 'seconds', r['seconds'], 'mean', r['mean'])
print('percentiles', json.dumps(r['percentiles'], ensure_ascii=False))
print('hist', r['histogram']['counts'])
EOF
echo "== top3 / bottom3 =="
$PY - <<'EOF'
import json
n = 0
for line in open('${HOME}/clf/score_skypile_worker/samples.jsonl', encoding='utf-8'):
    d = json.loads(line)
    if n < 3 or (d['kind'] == 'bottom' and n < 6):
        print(d['kind'], d['score'], '|', ' '.join(d['text'].split())[:110])
    n += 1
EOF
