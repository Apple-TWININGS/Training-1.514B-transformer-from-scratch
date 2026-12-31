#!/bin/bash
U='https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/20261201/zhwiki-20261201-pages-articles.xml.bz2'
T=/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/speed; mkdir -p $T; cd $T; rm -f um_*
echo '=== Umea 8 parallel 8MB ranges, 35s max'
for i in 0 1 2 3 4 5 6 7; do
  s=$((i*8388608)); e=$((s+8388607))
  ( curl -sL --max-time 35 -r $s-$e -o um_$i "$U" ) &
done
wait
ls -l um_* | awk '{s+=$5} END {print "umea 8-parallel total bytes:", s}'
rm -f um_*
echo '=== rsync availability / listing'
which rsync || echo no-rsync
timeout 20 rsync --list-only rsync://ftp.acc.umu.se/mirror/wikimedia.org/ 2>&1 | head -10
echo '=== check zhwiki 20261201 file list (maybe smaller multistream chunks)'
curl -sL --max-time 25 'https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/20261201/' | grep -oE 'zhwiki-20261201-[a-z0-9.-]+\.(bz2|7z|gz)' | sort -u | head -30
echo '=== multistream size'
curl -sIL --max-time 20 'https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/20261201/zhwiki-20261201-pages-articles-multistream.xml.bz2' | grep -Ei '^HTTP/|content-length' | tail -3
