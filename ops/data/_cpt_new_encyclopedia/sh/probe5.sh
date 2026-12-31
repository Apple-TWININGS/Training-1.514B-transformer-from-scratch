#!/bin/bash
echo '=== files Nov 4 18:00 - Nov 5 12:00 in /root'
find /root -maxdepth 1 -type f -newermt '2026-11-04 18:00' ! -newermt '2026-11-05 12:00' -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' | sort | head -80
echo '=== zws.sh'; cat /root/_zws.sh 2>/dev/null | head -60
echo '=== grep new4_bins'
grep -rIl 'new4_bins' /root/*.py /root/*.sh /root/*.log 2>/dev/null | head -20
echo '=== any "wiki" scripts Nov 4-5'
find /root -maxdepth 2 -type f \( -name '*.py' -o -name '*.sh' -o -name '*.log' \) -newermt '2026-11-04 00:00' ! -newermt '2026-11-06 00:00' -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' 2>/dev/null | sort | tail -40
echo '=== new4_bins'
ls -la /root/autodl-tmp/new4_bins/ 2>/dev/null | head -20
ls -la /root/autodl-tmp/new4_bins/zhwiki 2>/dev/null | head
