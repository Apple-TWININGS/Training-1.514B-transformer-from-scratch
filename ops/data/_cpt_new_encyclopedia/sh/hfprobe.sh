#!/bin/bash
echo '=== wikimedia/wikipedia configs'
curl -sL --max-time 30 'https://hf-mirror.com/api/datasets/wikimedia/wikipedia' | /root/miniconda3/bin/python -c "import sys,json; d=json.load(sys.stdin); print(d.get('id')); print([ (c.get('config')) for c in d.get('cardData',{}).get('configs',[])][:10]); print('lastModified', d.get('lastModified')); print('siblings', len(d.get('siblings',[])))" 2>&1 | head -20
echo '=== HF search zhwiki / zh wikipedia datasets'
curl -sL --max-time 40 'https://hf-mirror.com/api/datasets?search=zhwiki&limit=30' | /root/miniconda3/bin/python -c "import sys,json; d=json.load(sys.stdin); print('\n'.join(x['id'] + ' | ' + str(x.get('lastModified')) for x in d))" 2>&1 | head -40
echo '=== HF search chinese wikipedia'
curl -sL --max-time 40 'https://hf-mirror.com/api/datasets?search=wikipedia%20chinese&limit=30' | /root/miniconda3/bin/python -c "import sys,json; d=json.load(sys.stdin); print('\n'.join(x['id'] + ' | ' + str(x.get('lastModified')) for x in d))" 2>&1 | head -40
echo '=== modelscope resolve test'
curl -sL -r 0-1048575 --max-time 30 -o /dev/null -w 'modelscope: http=%{http_code} size=%{size_download} time=%{time_total} speed=%{speed_download} url=%{url_effective}\n' 'https://modelscope.cn/api/v1/datasets/opencsg/chinese-fineweb-edu-v2/repo?Revision=master&FilePath=data/00000.parquet'
echo '=== HF 8 parallel 4MB ranges'
T=/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/speed; mkdir -p $T; cd $T; rm -f hf_*
for i in 0 1 2 3 4 5 6 7; do
  s=$((i*4194304)); e=$((s+4194303))
  ( curl -sL --max-time 25 -r $s-$e -o hf_$i 'https://hf-mirror.com/datasets/opencsg/chinese-fineweb-edu-v2/resolve/main/data/00000.parquet' ) &
done
wait
ls -l hf_* | awk '{s+=$5} END {print "hf 8-parallel total bytes in <=25s:", s}'
rm -f hf_*
