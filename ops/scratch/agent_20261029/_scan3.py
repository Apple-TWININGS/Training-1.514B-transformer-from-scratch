import re,pathlib
root=pathlib.Path('.')
files=sorted(list(root.glob('models/*.py'))+list(root.glob('tests/*.py'))+[root/'conftest.py',root/'console_utf8.py'])
skip={'tests/test_config_1b.py','tests/test_draft_claims.py'}
pat=re.compile(r'1B|65536|1536|20\.6|25B|14\.3|11,?871|35,?100|33,?026|1,?031,?906|163|6\.8 天|n_kv|hidden=5120')
out=[]
for p in files:
    rel=p.relative_to(root).as_posix()
    if rel in skip: continue
    for i,l in enumerate(p.read_text(encoding='utf-8').splitlines(),1):
        if pat.search(l): out.append(f'{rel}:{i}: {l.strip()[:160]}')
(root/'__num.txt').write_text('\n'.join(out),encoding='utf-8')
print(len(out))
