# -*- coding: utf-8 -*-
import json, re, statistics
qa = json.load(open('ops/data/_cpt_new_encyclopedia/remote_result/wiki_s2_qa_kept.json', encoding='utf-8'))
n = len(qa)
gaps = [r'包括：。', r'面积，', r'人口\s*\n', r'为。', r'。的', r'属于[。，]', r'的时区为', r'为UTC', r'，\s*。', r'：\s*。', r'位为。', r'为，', r'是。', r'为\s*\n']
cnt = {p: 0 for p in gaps}
docs_gap = 0
commune = 0
for r in qa:
    t = r['text']
    hits = sum(len(re.findall(p, t)) for p in gaps)
    for p in gaps:
        if re.search(p, t): cnt[p] += 1
    if hits >= 3: docs_gap += 1
    if ('市镇' in t or '市鎮' in t) and ('法国' in t or '法國' in t):
        commune += 1
print('n', n, 'docs_with_gap>=3', docs_gap, 'commune-like', commune)
print(cnt)
# length distribution
lens = sorted(len(r['text']) for r in qa)
print('chars p10/25/50/75/90', lens[int(.1*n)], lens[int(.25*n)], lens[int(.5*n)], lens[int(.75*n)], lens[int(.9*n)])
nt = sorted(r['ntok'] for r in qa)
print('ntok p10/25/50/75/90', nt[int(.1*n)], nt[int(.25*n)], nt[int(.5*n)], nt[int(.75*n)], nt[int(.9*n)])
print('ntok<200', sum(1 for x in nt if x < 200), 'chars<600', sum(1 for x in lens if x < 600))
# top titles patterns
print('sample titles', [r['title'] for r in qa[:15]])
print('titles with 法国/市镇', sum(1 for r in qa if ('市镇' in r['text'] or '市鎮' in r['text'])))
