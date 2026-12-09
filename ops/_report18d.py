#!/usr/bin/env python3
"""Local post-processing: corrected classification, derived checks, markdown tables."""
import json, statistics

P = 'docs/data/anneal-code18d-audit-20261209.json'
d = json.load(open(P, encoding='utf-8'))
prof = d['profiles']

ZH = {"new_zh", "new_zh_mnbvc", "new_zh_tech", "new_edu_zh", "new_law_zh",
      "new_bio_zh", "new_reason_zh", "new_dialogue_zh", "new_story_zh",
      "new_letter_zh", "new_fiction_zh", "new_oss_zh", "extra_zh_story",
      "new_encyclopedia", "new_subject", "new_k12", "new_letter",
      "new_instr_zh", "new_user_dialogue", "table_rag", "replay_zh",
      "new_behavior", "new_math_zh"}
CODE = {"code_add", "code_dl", "code_dl2", "code_gold", "new_project_code",
        "new_foreign_code", "replay_code"}
EN = {"new_foreign_en", "replay_en", "new_foreign_math", "replay_math", "instr",
      "agent_traj", "new_rpg_rules"}
MIX = {"new_api_know"}

for n, b in prof.items():
    b['cls'] = 'zh' if n in ZH else ('code' if n in CODE else ('en' if n in EN else 'mixed'))

# recompute flags with corrected classification
flags = {}
for n, b in prof.items():
    fs = []
    if b['eos_per_200k'] is not None and b['eos_per_200k'] < 20:
        fs.append(('eos_low', f"EOS 密度 {b['eos_per_200k']}/200k <20"))
    if b['shard_end_eos_frac'] is not None and b['shard_end_eos_frac'] < 1.0:
        miss = [s['file'] for s in b['sampled_shards']
                if not s.get('last_is_eos')]
        fs.append(('shard_tail', f"{b['n_shards'] - b['shards_ending_eos']}/{b['n_shards']} shard 末尾非 EOS"))
    q = b.get('quality') or {}
    cjk = q.get('median_cjk')
    if cjk is not None:
        if b['cls'] == 'zh' and cjk < 0.3:
            fs.append(('cjk_low', f"CJK {cjk} <0.3（中文桶）"))
        if b['cls'] in ('en', 'code') and cjk > 0.2:
            fs.append(('cjk_high', f"CJK {cjk} >0.2（英/代码桶）"))
    if q.get('tpl_rate', 0) > 0.3:
        fs.append(('tpl', f"样板词 {q['tpl_rate']:.0%}"))
    if q.get('lic_rate', 0) > 0.3:
        fs.append(('lic', f"license {q['lic_rate']:.0%}"))
    wd = b.get('within_dup_rate')
    if wd is not None and wd > 0.05:
        fs.append(('within_dup', f"桶内重复 {wd:.1%}"))
    for key, label in (('declared_tokens', '声明'), ('train_tokens', 'train_tokens')):
        ref = b[key]
        if ref and b['actual_tokens']:
            diff = (b['actual_tokens'] - ref) / ref
            if abs(diff) > 0.05:
                fs.append((f'{key}_diff', f"实际 vs {label} {diff:+.1%}"))
    x = [p for p in d['cross_dup_top'] if n in (p['a'], p['b']) and p['frac_of_min'] > 0.05]
    if x:
        top = max(x, key=lambda p: p['frac_of_min'])
        other = top['b'] if top['a'] == n else top['a']
        fs.append(('cross_dup', f"跨桶重复 {top['frac_of_min']:.1%} w/ {other}"))
    flags[n] = [{'code': c, 'msg': m} for c, m in fs]

d['classification'] = {n: prof[n]['cls'] for n in prof}
d['flags_raw'] = d['flags']
d['flags'] = flags
d['totals_check'] = {
    'sum_actual_tokens': sum(b['actual_tokens'] for b in prof.values()),
    'sum_declared_tokens': sum(b['declared_tokens'] for b in prof.values()),
    'sum_train_tokens': sum(b['train_tokens'] for b in prof.values()),
    'manifest_total_train_tokens': d['manifest']['total_train_tokens'],
    'sum_docs': sum(b['docs'] for b in prof.values()),
    'sum_shards': sum(b['n_shards'] for b in prof.values()),
    'sum_bytes': d['totals']['bytes'],
}
json.dump(d, open(P, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

out = []
w = out.append
mono = lambda x: f"{x:,}"
w(f"# derived")
w(f"total_actual {mono(d['totals_check']['sum_actual_tokens'])}")
w(f"total_declared {mono(d['totals_check']['sum_declared_tokens'])}")
w(f"total_train {mono(d['totals_check']['sum_train_tokens'])}")
w(f"manifest_total_train {mono(d['totals_check']['manifest_total_train_tokens'])}")
w(f"total_docs {mono(d['totals_check']['sum_docs'])}")
w(f"total_shards {d['totals_check']['sum_shards']}")
w(f"total_bytes {d['totals_check']['sum_bytes']:,}")
w(f"delta manifest_vs_actual {(d['totals_check']['manifest_total_train_tokens']-d['totals_check']['sum_actual_tokens'])/d['totals_check']['sum_actual_tokens']:+.2%}")
w("")
w("| bucket | cls | shards | 实际tokens | 声明tokens | train_tokens | 文档数 | EOS/20万 | 末尾EOS | 中位字数 | 中位CJK | 代码率 | 样板词 | license | 桶内重复 | 抽样文档 |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
order = ['replay_en','new_zh','new_encyclopedia','replay_code','new_zh_mnbvc','replay_math',
         'new_foreign_code','new_foreign_en','new_foreign_math','table_rag','agent_traj',
         'instr','new_subject','extra_zh_story','new_math_zh','replay_zh','new_k12','new_reason_zh',
         'new_edu_zh','new_law_zh','new_zh_tech','new_behavior','new_project_code','new_dialogue_zh',
         'new_oss_zh','new_behavior','new_instr_zh','new_rpg_rules','new_user_dialogue',
         'new_fiction_zh','new_letter','new_story_zh','new_bio_zh','new_api_know','new_letter_zh']
seen = set()
for n in order + [x for x in prof if x not in order]:
    if n in seen or n not in prof:
        continue
    seen.add(n)
    b = prof[n]
    q = b.get('quality') or {}
    w("| {} | {} | {} | {} | {} | {} | {} | {} | {}/{} | {} | {} | {} | {} | {} | {} | {} |".format(
        n, b['cls'], b['n_shards'], mono(b['actual_tokens']), mono(b['declared_tokens']),
        mono(b['train_tokens']), mono(b['docs']), b['eos_per_200k'],
        b['shards_ending_eos'], b['n_shards'],
        q.get('median_chars'), q.get('median_cjk'), q.get('code_rate'),
        q.get('tpl_rate'), q.get('lic_rate'), b.get('within_dup_rate'),
        q.get('n_docs_sampled')))
w("")
w("## flags")
for n, fs in flags.items():
    if fs:
        w(f"- {n}: " + "; ".join(f"{x['code']}:{x['msg']}" for x in fs))
w("")
w("## tpl/license word detail (flagged buckets)")
for n in ('replay_code', 'new_zh_tech', 'new_encyclopedia', 'new_project_code', 'new_subject'):
    q = prof[n].get('quality') or {}
    w(f"- {n}: tpl={q.get('tpl_rate')} lic={q.get('lic_rate')} http={q.get('http_rate')} words={ {k:v for k,v in (q.get('tpl_word_hits') or {}).items() if v} }")
w("")
w("## eos density extremes")
vals = sorted(((b['eos_per_200k'], n) for n, b in prof.items() if b['eos_per_200k']))
w("min: " + ", ".join(f"{n}={v}" for v, n in vals[:5]))
w("max: " + ", ".join(f"{n}={v}" for v, n in vals[-5:]))
w("")
w("## cross dup")
for p in d['cross_dup_top'][:12]:
    w(f"- {p['a']} <-> {p['b']}: {p['shared']} shared, {p['frac_of_min']:.2%} of min")
w("## focus")
for k, v in d['focus_pairs'].items():
    w(f"- {k}: shared={v['shared']} frac={v['frac_of_min']}")
w("## tail-non-eos shards")
for n, b in prof.items():
    if b.get('shard_end_eos_frac', 1) < 1.0:
        w(f"- {n}: {b['n_shards'] - b['shards_ending_eos']} of {b['n_shards']} shards")
open('_report18d.out', 'w', encoding='utf-8').write("\n".join(out))
print("ok", len(out))
