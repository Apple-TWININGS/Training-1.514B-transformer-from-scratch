# -*- coding: utf-8 -*-
import json, re, collections
q = json.load(open('ops/data/_cpt_new_encyclopedia/remote_result/qa_encyclopedia.json', encoding='utf-8'))
w = q['zhwiki']['picks']
# picks only 20; better use summary issues already
print('wiki summary n', q['zhwiki']['summary']['n'], 'issues', q['zhwiki']['summary']['issues'])
print('edu summary n', q['zh_edu']['summary']['n'], 'issues', q['zh_edu']['summary']['issues'])
# drop samples keys/examples
for nm, p in (('wiki', 'ops/data/_cpt_new_encyclopedia/remote_result/wiki_drop_samples.json'), ('edu', 'ops/data/_cpt_new_encyclopedia/remote_result/edu_drop_samples.json')):
    d = json.load(open(p, encoding='utf-8'))
    print('==== drop sample keys', nm, list(d.keys()))
    for k in list(d.keys())[:12]:
        ex = d[k][0]
        print('  ', k, '|', str(ex.get('title') or ex.get('source')), '|', str(ex.get('sample', ex))[:160].replace('\n', ' '))
