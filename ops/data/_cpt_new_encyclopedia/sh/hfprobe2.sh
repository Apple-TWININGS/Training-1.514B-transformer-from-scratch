#!/bin/bash
for ds in 'ffatty/plaintext-wikipedia-full-chinese' 'oldmaize/plaintext-wikipedia-full-chinese' 'Jax-dan/zhwiki-latest' 'tzbkk/zhwiki-ob'; do
  echo "===== $ds"
  curl -sL --max-time 30 "https://hf-mirror.com/api/datasets/$ds" | /root/miniconda3/bin/python -c "
import sys,json
try:
 d=json.load(sys.stdin)
 print('id',d.get('id'),'lastModified',d.get('lastModified'),'downloads',d.get('downloads'))
 print('cardData', {k:v for k,v in (d.get('cardData') or {}).items() if k in ('license','language','pretty_name','tags','dataset_info','configs')} if isinstance(d.get('cardData'),dict) else None)
 sib=d.get('siblings') or []
 print('siblings', len(sib), [s.get('rfilename') for s in sib[:25]])
except Exception as e:
 print('ERR',e)
"
  echo '--- README head'
  curl -sL --max-time 20 "https://hf-mirror.com/datasets/$ds/raw/main/README.md" | head -c 1200
  echo
done
echo '===== modelscope alternatives'
curl -sL --max-time 30 'https://modelscope.cn/api/v1/datasets/opencsg/chinese-fineweb-edu-v2/repo/tree?Revision=master&Root=data' | head -c 600
echo
