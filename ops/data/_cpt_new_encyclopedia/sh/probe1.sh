#!/bin/bash
echo '=== root dirs (recent)'
ls -lat /root/autodl-tmp/ | head -45
echo '=== zhwiki_clean mtimes'
ls -la /root/autodl-tmp/zhwiki_clean/ | head -6
stat /root/autodl-tmp/zhwiki_clean/zhwiki_p0_0001.bin | grep -E 'Modify|Change|Birth'
echo '=== grep scripts mentioning zhwiki_clean'
grep -rIl --include='*.py' --include='*.sh' --include='*.md' --include='*.json' 'zhwiki_clean' /root/autodl-tmp/ 2>/dev/null | head -30
echo '=== maybe source dirs'
ls -d /root/autodl-tmp/*wiki* /root/autodl-tmp/*hf* /root/autodl-tmp/*raw* /root/autodl-tmp/*src* 2>/dev/null
echo '=== /root files'
ls -lat /root/ | head -30
