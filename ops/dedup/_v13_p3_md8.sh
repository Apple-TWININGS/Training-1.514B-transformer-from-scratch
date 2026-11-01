set -u
PY=/root/miniconda3/bin/python
ls -la /root/autodl-tmp/_md8/ | head -30
echo "=== _md8/fp inventory ==="
$PY - <<'PY'
import os, json, time
D='/root/autodl-tmp/_md8/fp'
S='/root/autodl-tmp/corpus-v13'
man=json.load(open(S+'/manifest.json'))
P=man['profiles']
fs=sorted(os.listdir(D))
live=[]; dead=[]
for f in fs:
    p=os.path.join(D,f)
    (live if os.path.exists(p) else dead).append(f)
print('total',len(fs),'live',len(live),'dead',len(dead))
print('dead:',dead)
names=[f[:-4] for f in live if f.endswith('.npy')]
print('live npy names (%d):'%len(names), names)
print('other files:', [f for f in live if not f.endswith('.npy')])
print()
# staleness vs v13 realpath
print('%-14s %14s %12s %10s %8s'%('profile','fp_mtime','bin_mtime','fp_MB','stale'))
for n in sorted(names):
    if n not in P: 
        print('%-14s NOT IN v13 manifest'%n); continue
    sh=P[n]['shards'][0]['file']
    b=os.path.realpath(os.path.join(S,n,sh))
    f=os.path.join(D,n+'.npy')
    tb=os.path.getmtime(b); tf=os.path.getmtime(f)
    sz=os.path.getsize(f)
    print('%-14s %14.1f %12.1f %10.1f %8s'%(n,tf,tb,sz/1e6,'YES' if tf<tb else 'no'))
PY
echo "=== which profiles in v13 are NOT covered by _md8/fp ==="
$PY - <<'PY'
import os, json
D='/root/autodl-tmp/_md8/fp'
S='/root/autodl-tmp/corpus-v13'
man=json.load(open(S+'/manifest.json'))
P=man['profiles']
have={f[:-4] for f in os.listdir(D) if f.endswith('.npy') and os.path.exists(os.path.join(D,f))}
missing=[n for n in sorted(P) if n not in have]
print('have %d / %d; missing %d:'%(len(have),len(P),len(missing)))
print(missing)
print('missing tokens = %.4fB'%(sum(P[n]['train_tokens'] for n in missing)/1e9))
PY
