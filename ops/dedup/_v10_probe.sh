#!/bin/bash
set -u
cd /root/autodl-tmp
echo "== disk =="
df -h /root/autodl-tmp / | grep -v Filesystem
echo "== v8/v9 size =="
du -sh corpus-v8 corpus-v9 _v9work/fp 2>/dev/null
echo "== shard bin sizes (v8 vs v9) =="
for n in za__00000 za__00001 zn__00207; do
  echo -n "v8/$n "; stat -c %s corpus-v8/$n/$n.bin
  echo -n "v9/$n "; stat -c %s corpus-v9/$n/$n.bin
done
echo "== fp files count =="
ls _v9work/fp | wc -l
ls _v9work/fp | grep -c '^.\.' 
echo "== p1 stats =="
head -8 _v9work/fp/p1_stats28.json
echo "== v9 manifest head =="
python3 -c "import json;m=json.load(open('/root/autodl-tmp/corpus-v9/manifest.json'));print(list(m.keys()));print(m['corpus_version'],m['derived_from'],m['total_train_tokens'],m['total_bytes']);print('nprof',len(m['profiles']))" 2>&1 | head -20
echo "== nproc/mem/cgroup =="
nproc
free -m | head -3
cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null
echo "== python =="
/root/miniconda3/bin/python -c "import numpy,sys;print(sys.version);print(numpy.__version__)"
echo "== v9 za/zn tokens per manifest =="
/root/miniconda3/bin/python - <<'PY'
import json
m=json.load(open('/root/autodl-tmp/corpus-v9/manifest.json'))
p=m['profiles']
sh=sorted(n for n in p if n.startswith(('za__','zn__')))
print(len(sh), sum(p[n]['train_tokens'] for n in sh))
print('total', m['total_train_tokens'])
print('doclevel keys', [k for k in m if 'dedup' in k])
PY
