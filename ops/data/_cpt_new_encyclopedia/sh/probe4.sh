#!/bin/bash
echo '=== files Nov 3-6 in /root (scripts/logs)'
find /root -maxdepth 1 -type f -newermt '2026-11-03' ! -newermt '2026-11-06' -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' | sort | head -60
echo '=== zhwiki log'
ls -la /root/*zhwiki* /root/*zhdl* /root/_zws* 2>/dev/null
echo '--- _zhwiki.log'; tail -20 /root/_zhwiki.log 2>/dev/null
echo '--- _zhdl.sh'; cat /root/_zhdl.sh 2>/dev/null | head -60
echo '=== new4 zhwiki stat'; cat /root/autodl-tmp/new4/zhwiki/_stat_zhwiki.json
echo '=== any wiki jsonl raw?'
find /root/autodl-tmp -maxdepth 2 -iname '*wiki*' -newermt '2026-11-01' ! -newermt '2026-11-10' -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' 2>/dev/null | sort | head -30
