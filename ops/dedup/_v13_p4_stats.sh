set -u
PY=/root/miniconda3/bin/python
echo "=== _md8/fp/stats.json (fp-time token counts) vs now ==="
$PY - <<'PY'
import json, os
S='/root/autodl-tmp/corpus-v13'
man=json.load(open(S+'/manifest.json')); P=man['profiles']
st=json.load(open('/root/autodl-tmp/_md8/fp/stats.json'))
print('stats keys:', list(st.keys())[:10] if isinstance(st,dict) else type(st))
prof = st.get('profiles', st)
bad=[]
for n in sorted(prof):
    r=prof[n]
    if not isinstance(r,dict): continue
    sh=P[n]['shards'][0]['file'] if n in P else None
    if not sh: 
        print('%-16s not in v13'%n); continue
    now=os.path.getsize(os.path.join(S,n,sh))//2
    old=r.get('tokens')
    flag=''
    if old is not None and old!=now:
        flag='  <== TOKENS CHANGED %+d'%(now-old); bad.append(n)
    print('%-16s old_tok=%12s now=%12d uniq=%10s%s'%(n,old,now,r.get('uniq'),flag))
print()
print('profiles whose byte length changed since fp:',len(bad),bad)
PY
