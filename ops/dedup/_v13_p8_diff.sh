set -u
PY=/root/miniconda3/bin/python
$PY - <<'PY'
import json, os
S='/root/autodl-tmp/corpus-v13'
man=json.load(open(S+'/manifest.json'))['profiles']
s1=json.load(open('/root/autodl-tmp/_v13work/fp/stats.json'))['profiles']
s2=json.load(open('/root/autodl-tmp/_v13work/fp2/stats.json'))['profiles']
print('%-14s %14s %14s %12s'%('profile','tok_run1','tok_run2','delta'))
bad=[]
for n in sorted(man):
    t1=s1.get(n,{}).get('tokens'); t2=s2.get(n,{}).get('tokens')
    d=(t2-t1) if (t1 is not None and t2 is not None) else None
    if d is None or d!=0:
        bad.append((n,t1,t2,d))
        print('%-14s %14s %14s %12s  <=='%(n,t1,t2,d))
print()
print('total run1=',sum(v['tokens'] for v in s1.values()))
print('total run2=',sum(v['tokens'] for v in s2.values()))
print('n changed/absent:',len(bad))
print()
print('=== 现在这些文件的实际状态 ===')
for n,t1,t2,d in bad:
    p=os.path.join(S,n,man[n]['shards'][0]['file'])
    if os.path.exists(p):
        print('%-14s now=%d bytes  mtime=%.1f  realpath=%s'%(n,os.path.getsize(p),os.path.getmtime(p),os.path.realpath(p)))
    else:
        print('%-14s MISSING (dangling)'%n)
PY
echo
echo "=== 顶层 corpus-* 目录与时间戳 ==="
ls -ld /root/autodl-tmp/corpus-* 2>/dev/null
