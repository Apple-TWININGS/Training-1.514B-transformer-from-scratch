import json,pathlib,ast,re
root=pathlib.Path('.')
out=[]
b=json.loads(pathlib.Path('docs/bench/bench200.json').read_text(encoding='utf-8'))
dims=sorted({it.get('dim') or it.get('dimension') or it.get('category') for it in b})
out.append(f'bench200 items={len(b)} dims={len(dims)} -> {dims}')
# summary_tables table funcs
src=pathlib.Path('research/summary_tables.py').read_text(encoding='utf-8')
t=ast.parse(src)
fns=[n.name for n in t.body if isinstance(n,ast.FunctionDef)]
out.append(f'summary_tables funcs={len(fns)}: {fns}')
# persona_probe test count
src2=pathlib.Path('tests/test_persona_probe.py').read_text(encoding='utf-8')
t2=ast.parse(src2)
pp=[n.name for n in ast.walk(t2) if isinstance(n,ast.FunctionDef) and n.name.startswith('test')]
out.append(f'persona_probe tests={len(pp)}')
# posttrain tests
src3=pathlib.Path('tests/test_posttrain.py').read_text(encoding='utf-8')
t3=ast.parse(src3)
pt=[n.name for n in ast.walk(t3) if isinstance(n,ast.FunctionDef) and n.name.startswith('test')]
out.append(f'posttrain tests={len(pt)}')
pathlib.Path('__out.txt').write_text('\n'.join(out),encoding='utf-8')
