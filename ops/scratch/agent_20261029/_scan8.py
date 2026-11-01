import pathlib,re,json
root=pathlib.Path('.')
out=[]
def show(pat,path,label):
    p=root/path
    if not p.exists(): out.append(f'[{label}] MISSING {path}'); return
    for i,l in enumerate(p.read_text(encoding='utf-8',errors='replace').splitlines(),1):
        if re.search(pat,l): out.append(f'[{label}] {path}:{i}: {l.strip()[:130]}')
show(r'def corpus_sentences|12 <=|<= 120|len\(s\)|pool|20', 'research/talk_eval.py','talk_eval')
show(r'EOS_ID|default_eos_id|23316', 'research/sft_eos.py','sft_eos')
show(r'23316|EOS_ID', 'ops/posttrain/sft_eos.py','ops_sft_eos')
out.append('--- ngrams / goldens ---')
for g in ['docs/bench/golden_47.json','research/results/golden-47.json','docs/bench/安全对齐-47题逐条.md']:
    out.append(f'{g}: {(root/g).exists()}')
out += [f'bench files: {p.name}' for p in sorted(root.glob('docs/bench/*'))]
out += [f'labels: {p.name}' for p in sorted(root.glob('ops/recipes/*'))]
pathlib.Path('__out.txt').write_text('\n'.join(out),encoding='utf-8')
