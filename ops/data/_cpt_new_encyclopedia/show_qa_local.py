# -*- coding: utf-8 -*-
import json
d = json.load(open('ops/data/_cpt_new_encyclopedia/remote_result/qa_encyclopedia.json', encoding='utf-8'))
print(d.keys(), d['zh_edu'].keys())
for p in d['zh_edu']['picks']:
    print("[%s] src=%s score=%s ntok=%s chars=%s :: %s" % (p['i'], p['source'], p['score'], p['ntok'], p['chars'], p['excerpt'][:230]))
print('---wiki keys---', list(d['zhwiki']['picks'][0].keys()))
for p in d['zhwiki']['picks']:
    print("[%s] %s ntok=%s chars=%s :: %s" % (p['i'], p['title'], p['ntok'], p['chars'], p['excerpt'][:200]))
