#!/bin/bash
set -u
D=/root/autodl-tmp/sft250m
echo "=== 服务器上 sft-qa5*.json 的身份 ==="
for f in $D/sft-qa5.json $D/sft-qa5-v3yuwen.json $D/sent-v3yuwen.json; do
  [ -f "$f" ] || { echo "  (缺 $(basename $f))"; continue; }
  python3 - "$f" <<'PY'
import json,sys,hashlib,pathlib
p=pathlib.Path(sys.argv[1]); b=p.read_bytes()
try: d=json.loads(b)['sft']
except Exception as e: d=None; 
if d is None:
    print(f"  {p.name:<28} {len(b):>12,} B  md5={hashlib.md5(b).hexdigest()[:12]}  （不是 sft 结构）")
else:
    L=sorted(len(x['answer']) for x in d); n=len(L)
    print(f"  {p.name:<28} {len(b):>12,} B  md5={hashlib.md5(b).hexdigest()[:12]}  N={n:,}"
          f"  p50={L[n//2]} p90={L[n*9//10]} p99={L[n*99//100]} max={L[-1]}")
PY
done
echo
echo "=== 服务器上那个 57,998,606 B 的 sft-qa5.json 到底长什么样（抽样 5 条）==="
/root/miniconda3/bin/python3.12 -c "
import json,pathlib
d=json.loads(pathlib.Path('/root/autodl-tmp/sft250m/sft-qa5.json').read_text(encoding='utf-8'))['sft']
from collections import Counter
print('  N =',f'{len(d):,}   source 数 =',len(Counter(x['source'] for x in d)))
for x in d[:3]:
    print('   ',repr(x['prompt'])[:90],'→',repr(x['answer'])[:70])
"
echo
echo "=== sft/ 目录下还有没有别的 sft-qa5 ==="
find /root -maxdepth 4 -name 'sft-qa5.json' -printf '%s  %p\n' 2>/dev/null
