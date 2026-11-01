import pathlib,re
out=[]
p=pathlib.Path('docs/research-plan.md')
t=p.read_text(encoding='utf-8')
for i,l in enumerate(t.splitlines(),1):
    if re.search(r'^#+.*1\.3|RTX 4090|120M|85\.06|卡时', l): out.append(f'RP:{i}: {l[:130]}')
g=pathlib.Path('teaching/generate.py')
out.append(f'teaching/generate.py exists={g.exists()}')
gt=g.read_text(encoding='utf-8')
for i,l in enumerate(gt.splitlines(),1):
    if re.search(r'top_k|top-k|argparse|max_new|add_argument', l): out.append(f'G:{i}: {l.strip()[:130]}')
pathlib.Path('__out.txt').write_text('\n'.join(out),encoding='utf-8')
