import pathlib,json,ast,re
root=pathlib.Path('.')
out=[]
# 1) test function counts for a few files
for f in ['tests/test_char_identity.py','tests/test_bench_golden.py','tests/test_persona_line_artifacts.py','tests/test_comment_policy.py']:
    src=(root/f).read_text(encoding='utf-8')
    t=ast.parse(src)
    n=sum(1 for x in ast.walk(t) if isinstance(x,ast.FunctionDef) and x.name.startswith('test'))
    out.append(f'{f}: test funcs={n}')
# 2) exams.json
cands=sorted(root.glob('research/results/persona-line/*'))
out.append('persona-line files: '+', '.join(p.name for p in cands))
for p in cands:
    if p.suffix=='.json':
        try:
            d=json.loads(p.read_text(encoding='utf-8'))
        except Exception as e:
            out.append(f'{p.name}: unparsable {e}'); continue
        if isinstance(d,dict):
            ks=list(d.keys())[:8]
            out.append(f'{p.name}: dict keys={ks}')
            for k in ('arms','records','items'):
                if k in d and isinstance(d[k],(list,dict)):
                    out.append(f'  {k} len={len(d[k])}')
        elif isinstance(d,list):
            out.append(f'{p.name}: list len={len(d)}')
pathlib.Path('__out.txt').write_text('\n'.join(out),encoding='utf-8')
