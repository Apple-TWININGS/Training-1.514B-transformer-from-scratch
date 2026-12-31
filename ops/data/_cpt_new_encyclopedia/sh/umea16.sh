#!/bin/bash
U='https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/20261201/zhwiki-20261201-pages-articles.xml.bz2'
T=/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/speed; mkdir -p $T; cd $T; rm -f u16_*
echo '=== Umea 16 parallel 4MB ranges, 25s max'
for i in $(seq 0 15); do
  s=$((i*4194304)); e=$((s+4194303))
  ( curl -sL --max-time 25 -r $s-$e -o u16_$i "$U" ) &
done
wait
ls -l u16_* | awk '{s+=$5} END {print "umea 16-parallel total bytes:", s}'
rm -f u16_*
echo '=== checksums'
curl -sL --max-time 25 'https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/20261201/dumpstatus.json' -o /tmp/dumpstatus.json -w 'code=%{http_code} size=%{size_download}\n'
head -c 300 /tmp/dumpstatus.json
echo
curl -sIL --max-time 20 'https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/20261201/zhwiki-20261201-pages-articles.xml.bz2' | grep -Ei '^HTTP/|last-modified|etag|content-length' | tail -6
