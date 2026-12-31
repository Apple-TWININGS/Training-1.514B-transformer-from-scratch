# -*- coding: utf-8 -*-
import json, re
qa = json.load(open('ops/data/_cpt_new_encyclopedia/remote_result/wiki_s2_qa_kept.json', encoding='utf-8'))
gaps = [r'包括：。', r'面积，', r'人口\s*\n', r'为。', r'的时区为', r'为UTC', r'：\s*。', r'为，']
gt = 0; gn = 0
for r in qa:
    t = r['text']
    hits = sum(len(re.findall(p, t)) for p in gaps)
    if hits >= 3:
        gt += r['ntok']; gn += 1
tot = sum(r['ntok'] for r in qa)
print('gap docs', gn, '/', len(qa), 'ntok', gt, '/', tot, 'share', round(gt / tot, 3))
# also count all - sample
