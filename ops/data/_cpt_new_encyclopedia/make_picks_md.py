# -*- coding: utf-8 -*-
import json
d = json.load(open('ops/data/_cpt_new_encyclopedia/remote_result/qa_encyclopedia.json', encoding='utf-8'))
for name in ('zhwiki', 'zh_edu'):
    s = d[name]['summary']
    print('####', name, 'summary mean:', json.dumps(s['summary']['mean'], ensure_ascii=False))
    print('####', name, 'p50:', json.dumps(s['summary']['p50'], ensure_ascii=False))
    print('####', name, 'p90:', json.dumps(s['summary']['p90'], ensure_ascii=False))
    print('####', name, 'issues:', json.dumps(s['issues'], ensure_ascii=False))
out = []
out.append('### zhwiki 20 picks\n')
out.append('| # | 条目标题 | ntok | chars | 摘录 |\n|---|---|---:|---:|---|')
for p in d['zhwiki']['picks']:
    ex = p['excerpt'][:150].replace('|', '\\|').replace('\n', ' ')
    title = (p['title'] or '').replace('|', '\\|')
    out.append('| %d | %s | %d | %d | %s |' % (p['i'], title, p['ntok'], p['chars'], ex))
out.append('\n### zh_edu 20 picks\n')
out.append('| # | source | score | ntok | chars | 摘录 |\n|---|---|---:|---:|---:|---|')
for p in d['zh_edu']['picks']:
    ex = p['excerpt'][:150].replace('|', '\\|').replace('\n', ' ')
    out.append('| %d | %s | %.3f | %d | %d | %s |' % (p['i'], p['source'], p['score'], p['ntok'], p['chars'], ex))
open('ops/data/_cpt_new_encyclopedia/picks_md.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('wrote picks_md.txt', len('\n'.join(out)))
