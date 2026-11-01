import pathlib,re
out=[]
sp=pathlib.Path('research/scales.py'); out.append(f'scales.py exists={sp.exists()}')
if sp.exists():
    t=sp.read_text(encoding='utf-8').splitlines()
    inblk=False
    for i,l in enumerate(t,1):
        if re.search(r'SCALES|1B|"S"|"M"|"L"|"XL"|non_emb|n_layer|d_model|vocab', l):
            out.append(f'S:{i}: {l[:140]}')
pathlib.Path('__out.txt').write_text('\n'.join(out),encoding='utf-8')
