#!/bin/bash
set -u
${HOME}/miniconda3/bin/python - <<'PY'
import json, pathlib, collections
d = pathlib.Path('${HOME}/qscore_web1pct')
rep = json.loads((d/'report.json').read_text(encoding='utf-8'))
print(f"=== 总体：文档 {rep['docs']:,} · 计分 token {rep['tokens_scored']:,} · 扫描率 {rep['rate']} · 用时 {rep['seconds']:.0f}s ===")
b = rep['buckets']
n = max(rep['docs'], 1)
print('  档位 A/B/C/D = ' + ' / '.join(f"{k} {b[k]:,} ({b[k]/n:.2%})" for k in 'ABCD'))
print('  分位 ' + ' · '.join(f"{k} {v:.4f}" for k, v in rep['score_pctl'].items()))
print('  外推淘汰量 D 档 ' + f"{rep['drop_tokens_est_D']:,} · C+D 档 {rep['drop_tokens_est_CD']:,}")
print()
print('=== per-profile ===')
print(f"{'profile':22s} {'docs':>9s} {'token':>12s} {'A%':>7s} {'C%':>7s} {'D%':>6s}")
for name, p in sorted(rep['per_profile'].items(), key=lambda kv: -kv[1]['tok']):
    n2 = max(p['docs'], 1); bb = p['buckets']
    print(f"{name:22s} {p['docs']:9,d} {p['tok']:12,d} {bb['A']/n2:7.2%} {bb['C']/n2:7.2%} {bb['D']/n2:6.2%}")

docs = [json.loads(l) for l in open(d/'docs.jsonl', encoding='utf-8') if l.strip()]
tot = sum(r['n'] for r in docs)
print()
print(f'=== 阈值-淘汰表（{len(docs):,} 篇 / {tot:,} token）===')
for t in (0.97, 0.96, 0.95, 0.94, 0.93, 0.90, 0.80):
    dt = sum(r['n'] for r in docs if r['q'] < t)
    dd = sum(1 for r in docs if r['q'] < t)
    print(f'  {t:.2f}: {dd:8,} 篇 ({dd/len(docs):6.2%}) · {dt:13,} token ({dt/tot:6.2%})')

print()
print('=== 0.94 阈值下 per-profile 淘汰率 ===')
agg = collections.defaultdict(lambda: [0, 0])
for r in docs:
    a = agg[r['p']]; a[0] += r['n']
    if r['q'] < 0.94: a[1] += r['n']
for name, (tt, dd) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
    print(f'  {name:22s} 池 {tt:12,d} · 淘汰 {dd:11,d} ({dd/max(tt,1):6.2%})')
print()
print('=== 特征均值 ===')
for k, v in rep['feature_mean'].items():
    print(f'  {k:20s} {v}')
PY
