# -*- coding: utf-8 -*-
import json
p = 'ops/data/_cpt_new_encyclopedia/remote_result/'
e = json.load(open(p + 'edu_clean_stats.json', encoding='utf-8'))
tot = e['rows_total']; kt = e['kept_rows']
mean_all = sum(v['mean_score_all'] * v['total'] for v in e['by_source'].values()) / tot
mean_kept = sum(v['mean_score_kept'] * v['kept'] for v in e['by_source'].values()) / kt
print('edu mean score all', round(mean_all, 4), 'kept', round(mean_kept, 4))
print('edu kept_chars', e['kept_chars'], 'chars_total', e['chars_total'])
z = json.load(open(p + 'zh_edu_stats.json', encoding='utf-8'))
print('edu dedup counters', z['counters'])
print('edu drop_tokens', z['drop_tokens'])
print('edu hits', json.dumps(z['hits'], ensure_ascii=False))
print('edu by_source kept tokens/docs:')
for s, v in z['by_source'].items():
    print('  ', s, v.get('kept_docs'), v.get('kept_tokens'), 'dropfull', v.get('drop_old_full'), 'dropp128', v.get('drop_old_p128'))
# share numbers
c = z['counters']; ct = c['checked_tokens']; ctok = c['checked_docs']
print('old full share tokens', round(z['drop_tokens']['old_full'] / ct * 100, 2), 'docs', round(c['drop_old_full_docs'] / ctok * 100, 2))
print('old p128 (extra) share tokens', round(z['drop_tokens']['old_p128'] / ct * 100, 2), 'docs', round(c['drop_old_p128_docs'] / ctok * 100, 2))
print('hits old union p128 docs share', round(z['hits']['used_union_V17_fixed2_old']['p128_docs'] / ctok * 100, 2), 'tokens', round(z['hits']['used_union_V17_fixed2_old']['p128_tokens'] / ct * 100, 2))
print('self', z['drop_tokens']['self_full'] + z['drop_tokens']['self_p128'], 'new', z['drop_tokens']['newtarget_p128'])
print('kept share of clean tokens', round(c['kept_tokens'] / (ct + ctok) * 100, 2))
w = json.load(open(p + 'zhwiki_stats.json', encoding='utf-8'))
print('wiki', w['counters'], w['drop_reason_tokens'])
print('wiki profile hits', json.dumps(w['profile_hits'], ensure_ascii=False))
print('wiki group hits', json.dumps(w['group_hits'], ensure_ascii=False))
print('wiki pre tokens', w['counters']['checked_pre_tokens'])
print('wiki lead share tokens', round(w['drop_reason_tokens']['dup_lead'] / w['counters']['checked_pre_tokens'] * 100, 2))
v = json.load(open(p + 'verify_final.json', encoding='utf-8'))
for k in v: print(k, v[k]['ok'], v[k]['total_tokens_incl_eos'], v[k]['total_docs'], len(v[k]['files']), v[k]['matches_stats'])
