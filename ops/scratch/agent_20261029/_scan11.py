import pathlib,io,tokenize,ast,re
root=pathlib.Path('.')
files=sorted(list(root.glob('models/*.py'))+list(root.glob('tests/*.py'))+[root/'conftest.py',root/'console_utf8.py'])
skip={'tests/test_config_1b.py','tests/test_draft_claims.py'}
pat=re.compile(r'\d+\s*(条|个|项|档|张|行|次|处)')
out=[]
for p in files:
    rel=p.relative_to(root).as_posix()
    if rel in skip: continue
    src=p.read_text(encoding='utf-8')
    texts=[]
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type==tokenize.COMMENT: texts.append((tok.start[0],tok.string))
    except Exception: pass
    try: t=ast.parse(src)
    except Exception: continue
    for node in ast.walk(t):
        if isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
            b=getattr(node,'body',None)
            if b and isinstance(b[0],ast.Expr) and isinstance(b[0].value,ast.Constant) and isinstance(b[0].value.value,str):
                for i,line in enumerate(b[0].value.value.splitlines(), start=b[0].lineno):
                    texts.append((i,line))
    for ln,line in texts:
        if pat.search(line): out.append(f'{rel}:{ln}: {line.strip()[:150]}')
pathlib.Path('__cnt.txt').write_text('\n'.join(out),encoding='utf-8')
print(len(out))
