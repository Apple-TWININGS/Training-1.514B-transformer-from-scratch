# -*- coding: utf-8 -*-
import json, random, collections, pathlib
random.seed(20270101)
SRC = '/root/autodl-tmp/sft_v20/sft10_2_full_mix_v1.jsonl'
by_tag = collections.defaultdict(list); by_src = collections.defaultdict(list)
for line in open(SRC, encoding='utf-8'):
    if not line.strip(): continue
    r = json.loads(line); by_tag[r['tag']].append(r)
    if r['tag'] == 'v5_replay': by_src[r.get('src_tag','')].append(r)
print('v5_replay src_tag top:', [(k, len(v)) for k, v in sorted(by_src.items(), key=lambda x: -len(x[1]))[:12]], flush=True)
plan = [('e_knowledge',1500),('e_llm_knowledge',700),('e_tsinghua',600),('e_cs408',700),('e_chemistry',250),('e_biology',250),('e_art',150),('e_astronomy',150),
        ('e_math_phys_cs',2500),('e_cot_zh',1000),('agent_tool',2500),('e_creative',2000),('e_safety',1200),('e_eq_action',600),('e_eq_action2',400),
        ('e_eq_second_person',300),('e_eq',200),('e_danger_refuse2',200),('e_eq_crisis',100),('e_english_vocab',800),('ifeval',500),('e_quote_instruct',500),('e_translation',30)]
rows = []; stats = {}
for tag, n in plan:
    pool = by_tag[tag]; k = min(n, len(pool)); take = random.sample(pool, k); rows += take; stats[tag] = k
rep = random.sample(by_tag['v5_replay'], min(5000, len(by_tag['v5_replay'])))
rows += rep; stats['v5_replay'] = len(rep)
print('general rows', len(rows), 'stats', stats, flush=True)
persona = json.load(open('/root/_n336_s16.json', encoding='utf-8'))['sft']
pers = []
for r in persona:
    for _ in range(4):
        pers.append({'prompt': r['prompt'], 'answer': r['answer'], 'tag': 'persona_s16', 'kind': r.get('kind')})
rows += pers
random.shuffle(rows)
out = '/root/_ds7b_sft_mix.jsonl'
with open(out, 'w', encoding='utf-8') as f:
    for r in rows:
        f.write(json.dumps({'prompt': r['prompt'], 'answer': r['answer'], 'tag': r.get('tag'), 'src_tag': r.get('src_tag')}, ensure_ascii=False) + '\n')
    n = len(rows)
print('TOTAL rows', n, 'file bytes', pathlib.Path(out).stat().st_size, flush=True)
json.dump({'total': n, 'general': len(rows)-len(pers), 'persona_copies': len(pers), 'plan': plan, 'v5_replay': len(rep)}, open('/root/_ds7b_sft_mix.summary.json','w'), ensure_ascii=False)
