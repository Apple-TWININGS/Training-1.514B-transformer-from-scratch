#!/bin/bash
echo '=== new4'; ls -lat /root/autodl-tmp/new4/ 2>/dev/null | head -30
echo '=== new4/zhwiki'; ls -la /root/autodl-tmp/new4/zhwiki/ 2>/dev/null | head -6
stat /root/autodl-tmp/new4/zhwiki/zhwiki_p0_0001.bin 2>/dev/null | grep -E 'Modify|Birth'
echo '=== /root logs mentioning zhdump or pages-articles'
ls -lat /root/*zh* /root/*wiki* /root/*dump* 2>/dev/null | head -30
grep -rl 'pages-articles' /root/*.py /root/*.sh /root/*.log 2>/dev/null | head -20
echo '=== new4 build scripts (names)'
ls -lat /root/*.py 2>/dev/null | tail -40
echo '=== find files referencing new4/zhwiki'
grep -rIl 'new4/zhwiki\|new4.*zhwiki' /root/*.py /root/*.sh /root/*.log 2>/dev/null | head
echo '=== ls dl'
ls -la /root/autodl-tmp/dl 2>/dev/null | head
ls -la /root/autodl-tmp/dl/zhwiki 2>/dev/null | head
echo '=== zhwiki dump log'
cat /root/_zhdump.log 2>/dev/null | tail -5
