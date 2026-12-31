#!/bin/bash
B=/root/autodl-tmp/corpus-knowledge-cpt/_enc_build
echo '--- zhwiki dl'; tail -4 $B/logs/zhwiki_dl.log
echo '--- zhedu dl'; tail -4 $B/logs/zh_edu_dl.log
echo '--- sizes'; ls -la /root/autodl-tmp/new_src/zhwiki_latest/*.bz2 /root/autodl-tmp/new_src/zh_edu_v2/*.parquet 2>/dev/null
du -sh /root/autodl-tmp/new_src/zhwiki_latest /root/autodl-tmp/new_src/zh_edu_v2 2>/dev/null
echo '--- cwt dirs'; ls -la /root/autodl-tmp/corpus-knowledge-cpt/cpt_new/ 2>/dev/null | head -20; ls -la /root/autodl-tmp/corpus-knowledge-cpt/cpt_new/cwt2hq 2>/dev/null | head; ls -la /root/autodl-tmp/corpus-knowledge-cpt/_cwt_build/ 2>/dev/null | head -25
echo '--- new_src cwt2hq'; ls -la /root/autodl-tmp/new_src/cwt2hq/ 2>/dev/null | head; ls -la /root/autodl-tmp/new_src/cwt2hq_dl/ 2>/dev/null | head
echo '--- disk'; df -h /root/autodl-tmp | tail -1
