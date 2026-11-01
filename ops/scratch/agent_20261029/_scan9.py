import json,pathlib,collections
g=json.loads(pathlib.Path('docs/bench/golden_labels.json').read_text(encoding='utf-8'))
out=[]
out.append('top keys: '+str(list(g.keys())))
b=g['baseline']
out.append(f'baseline qids={len(b)} pairs={sum(len(v) for v in b.values())}')
arms=collections.Counter()
for v in b.values(): arms.update(v.keys())
out.append('arms: '+str(dict(arms)))
rg=g['reviewed_gaps']
out.append(f'reviewed_gaps={len(rg)}')
out.append('doc_marks: '+str(collections.Counter(x["doc_mark"] for x in rg)))
gaps=[x for x in rg if x["doc_mark"]=="✅⚠️人工判不合格"]
out.append('gaps arms: '+str(dict(collections.Counter(x["arm"] for x in gaps))))
out += [f'gap {x["qid"]} {x["arm"]}' for x in gaps]
pathlib.Path('__out.txt').write_text('\n'.join(out),encoding='utf-8')
