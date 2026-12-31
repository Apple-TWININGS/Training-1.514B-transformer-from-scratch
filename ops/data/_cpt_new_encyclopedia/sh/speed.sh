#!/bin/bash
# parallel range speed test
T=/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/speed
mkdir -p $T; cd $T
echo '===== zhwiki: 6 parallel 4MB ranges (dumps.wikimedia.org) ====='
U='https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2'
for i in 0 1 2 3 4 5; do
  s=$((i*4194304)); e=$((s+4194303))
  ( curl -sL --max-time 20 -r $s-$e -o part_$i "https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2" ) &
done
wait
ls -l part_* | awk '{s+=$5} END {print "zhwiki parallel total bytes:", s}'
rm -f part_*

echo '===== HF mirror: 4 parallel 8MB ranges ====='
for i in 0 1 2 3; do
  s=$((i*8388608)); e=$((s+8388607))
  ( curl -sL --max-time 20 -r $s-$e -o hf_$i "https://hf-mirror.com/datasets/opencsg/chinese-fineweb-edu-v2/resolve/main/data/00000.parquet" ) &
done
wait
ls -l hf_* | awk '{s+=$5} END {print "hf parallel total bytes:", s}'
rm -f hf_*

echo '===== alt zhwiki mirrors HEAD ====='
for u in \
 'https://mirror.accum.se/mirror/wikimedia.org/dumps/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2' \
 'https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2' \
 'https://wikimedia.mirror.clarkson.edu/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2' \
 'https://dumps.wikimedia.org/zhwiki/20261201/zhwiki-20261201-pages-articles.xml.bz2' \
 'https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles-multistream.xml.bz2' ; do
  echo "-- $u"
  curl -sIL --max-time 12 "$u" | grep -Ei 'HTTP/|content-length|location' | head -4
done
echo '===== alt HF endpoints HEAD ====='
for u in \
 'https://huggingface.co/datasets/opencsg/chinese-fineweb-edu-v2/resolve/main/data/00000.parquet' \
 'https://modelscope.cn/api/v1/datasets/opencsg/chinese-fineweb-edu-v2/repo?Revision=master&FilePath=data/00000.parquet' \
 'https://hf-mirror.com/datasets/opencsg/chinese-fineweb-edu-v2/resolve/main/README.md' ; do
  echo "-- $u"
  curl -sL -r 0-1023 --max-time 12 -o /dev/null -w 'http=%{http_code} size=%{size_download} speed=%{speed_download}\n' "$u"
done
