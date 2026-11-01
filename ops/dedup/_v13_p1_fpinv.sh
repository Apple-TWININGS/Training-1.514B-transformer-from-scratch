set -u
PY=/root/miniconda3/bin/python
$PY - <<'PY'
import json,os,hashlib
S13='/root/autodl-tmp/corpus-v13'
m13=json.load(open(S13+'/manifest.json'))
P=m13['profiles']
print('n=',len(P),'total_tokens=',m13['total_train_tokens'])
# fpv10 inventory
FP='/root/autodl-tmp/_v10work/fpv10'
fps=sorted(os.listdir(FP))
print('fpv10 entries:',len(fps))
print(fps[:5],'...',fps[-3:])
print()
print('%-14s %13s %13s %8s %10s %s'%('profile','claimed_tok','file_tok','uniq_fp','fp_MB','reuse'))
rows=[]
tot_reuse=0; tot_new=0
for n in sorted(P):
    sh=P[n]['shards'][0]['file']
    p=os.path.join(S13,n,sh)
    rp=os.path.realpath(p)
    sz=os.path.getsize(p)
    tok=sz//2
    npy=os.path.join(FP,n+'.npy')
    have=os.path.exists(npy)
    uni='-'; mb='-'
    if have:
        import numpy as np
        a=np.load(npy,mmap_mode='r')
        uni=a.size; mb='%.0f'%(uni*8/1e6)
        del a
        reuse='YES'
        tot_reuse+=tok
    else:
        reuse='no'
        tot_new+=tok
    rows.append(dict(n=n,tok=tok,realpath=rp,claimed=P[n]['train_tokens'],have=have))
    print('%-14s %13d %13d %8s %10s %s'%(n,P[n]['train_tokens'],tok,uni,mb,reuse))
print()
print('reuse tokens=%.4fB  new tokens=%.4fB  sum=%.4fB'%(tot_reuse/1e9,tot_new/1e9,(tot_reuse+tot_new)/1e9))
print('sum claimed=%.6fB'%(sum(P[n]['train_tokens'] for n in P)/1e9))
json.dump(rows,open('/root/autodl-tmp/_v13work_probe.json','w'),indent=1)
# stale check: fp mtime vs bin mtime for reused
print()
print('--- stale check (reused ones): bin mtime vs npy mtime ---')
bad=0
for r in rows:
    if not r['have']: continue
    npy=os.path.join(FP,r['n']+'.npy')
    tb=os.path.getmtime(r['realpath']); tf=os.path.getmtime(npy)
    if tf < tb:
        bad+=1
        print('STALE',r['n'],'bin=%s npy=%s'%(tb,tf))
print('stale count(allowed only if bytes identical):',bad)
PY
echo "=== v13 symlink check: are the 64 dirs all symlinks? ==="
$PY - <<'PY'
import os,json
S='/root/autodl-tmp/corpus-v13'
m=json.load(open(S+'/manifest.json'))
P=m['profiles']
kinds={}
for n in sorted(P):
    d=os.path.join(S,n)
    if os.path.islink(d):
        t=os.readlink(d)
        kinds.setdefault('dirlink',[]).append(n)
        # print one example
    else:
        kinds.setdefault('dir',[]).append(n)
print({k:len(v) for k,v in kinds.items()})
print('example dirlink:', kinds.get('dirlink',[])[:3])
if kinds.get('dirlink'):
    n=kinds['dirlink'][0]; print(n,'->',os.readlink(os.path.join(S,n)))
# inside-dir link?
import glob
for n in ['arxiv_ml','paper_tex','ml_en','ml_zh','md_code','code_plus']:
    sh=P[n]['shards'][0]['file']
    p=os.path.join(S,n,sh)
    st=os.lstat(p)
    print('%-10s inlink=%s size=%d realpath=%s'%(n,os.path.islink(p),os.path.getsize(p),os.path.realpath(p)))
PY
