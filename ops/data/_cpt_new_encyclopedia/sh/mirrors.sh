#!/bin/bash
F=zhwiki-latest-pages-articles.xml.bz2
declare -a BASES=(
 'https://dumps.wikimedia.your.org/zhwiki/latest'
 'https://dumps.wikimedia.your.org/zhwiki/20261201'
 'http://wikipedia.c3sl.ufpr.br/zhwiki/latest'
 'http://wikipedia.c3sl.ufpr.br/zhwiki/20261201'
 'https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/latest'
 'https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/20261201'
 'https://files.scatter.red/wikimedia/zhwiki/latest'
 'https://wikimedia.mirror.clarkson.edu/zhwiki/20261201'
 'https://wikipedia.mirror.pdapps.org/zhwiki/latest'
 'https://wikipedia.mirror.pdapps.org/zhwiki/20261201'
 'https://wikidata.aerotechnet.com/zhwiki/latest'
 'https://download.wikipedia.com/zhwiki/latest'
 'https://mirror.accum.se/mirror/wikimedia.org/dumps/zhwiki/latest'
)
for b in "${BASES[@]}"; do
  f=$F
  case "$b" in *20261201*) f=zhwiki-20261201-pages-articles.xml.bz2;; esac
  u="$b/$f"
  echo "===== $u"
  curl -sIL --max-time 15 "$u" | grep -Ei '^HTTP/|content-length|location' | tail -4
  curl -sL --max-time 15 -r 0-2097151 -o /dev/null -w '  range 2MB: code=%{http_code} size=%{size_download} time=%{time_total} speed=%{speed_download}\n' "$u"
done
