#!/bin/bash
echo '=== ssh config on 002'
ls -la /root/.ssh/ 2>/dev/null
cat /root/.ssh/config 2>/dev/null | head -60
echo '=== known hosts hostnames'
cut -d' ' -f1 /root/.ssh/known_hosts 2>/dev/null | head -20
echo '=== proxy env'
env | grep -i proxy
echo '=== hosts'
cat /etc/hosts | head -20
echo '=== dns dumps'
getent hosts dumps.wikimedia.org | head
echo '=== test http (not https) 2MB'
curl -sL --max-time 20 -r 0-2097151 -o /dev/null -w 'http: code=%{http_code} size=%{size_download} time=%{time_total} speed=%{speed_download}\n' http://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2
echo '=== test -4 2MB'
curl -4 -sL --max-time 20 -r 0-2097151 -o /dev/null -w 'ipv4: code=%{http_code} size=%{size_download} time=%{time_total} speed=%{speed_download}\n' https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2
echo '=== test IPv6'
curl -6 -sL --max-time 10 -r 0-2097151 -o /dev/null -w 'ipv6: code=%{http_code} size=%{size_download} time=%{time_total} speed=%{speed_download}\n' https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2 2>&1 | tail -1
echo '=== test other files from dumps (dumpstatus) speed'
curl -sL --max-time 20 -o /dev/null -w 'json: code=%{http_code} size=%{size_download} time=%{time_total} speed=%{speed_download}\n' https://dumps.wikimedia.org/zhwiki/latest/dumpstatus.json
curl -sL --max-time 20 -o /dev/null -w 'listing: code=%{http_code} size=%{size_download} time=%{time_total} speed=%{speed_download}\n' https://dumps.wikimedia.org/zhwiki/20261201/
