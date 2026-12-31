#!/bin/bash
for d in /root/autodl-tmp/_dl /root/autodl-tmp/raw /root/autodl-tmp/src /root/autodl-tmp/clean_wiki_k12 /root/autodl-tmp/hf_extra /root/autodl-tmp/_hf_home; do
  echo "=== $d"; ls -lat "$d" 2>/dev/null | head -25
done
echo '=== scripts Dec 3-5'
find /root -maxdepth 3 -name '*.py' -newermt '2026-12-03' ! -newermt '2026-12-05' -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' 2>/dev/null | sort | head -60
echo '=== scripts mentioning zhwiki_p0'
grep -rIl --include='*.py' --include='*.sh' 'zhwiki_p0\|zhwiki-' /root/*.py /root/*.sh /root/autodl-tmp/*.py /root/autodl-tmp/*.sh /root/autodl-tmp/scripts 2>/dev/null | head -20
echo '=== hf_extra listing'
ls -la /root/autodl-tmp/hf_extra/ 2>/dev/null | head -30
echo '=== recent new_src'
ls -la /root/autodl-tmp/new_src/ /root/autodl-tmp/new_src/zh_edu_v2/ /root/autodl-tmp/new_src/zhwiki_latest/ 2>/dev/null
