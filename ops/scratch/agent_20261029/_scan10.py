import json,pathlib,re
out=[]
p=pathlib.Path('research/results/notes-probe-eval.json')
out.append(f'notes-probe-eval exists={p.exists()}')
if p.exists():
    d=json.loads(p.read_text(encoding='utf-8'))
    out.append('keys: '+str(list(d.keys())[:12]))
    st=d.get('stages')
    out.append('stages: '+str(st if not isinstance(st,dict) else list(st)))
t=pathlib.Path('paper/tables.md')
out.append(f'paper/tables.md exists={t.exists()}')
if t.exists():
    for i,l in enumerate(t.read_text(encoding='utf-8').splitlines(),1):
        if re.search(r'Table ?19|### |## ', l): out.append(f'T:{i}: {l[:110]}')
pathlib.Path('__out.txt').write_text('\n'.join(out),encoding='utf-8')
