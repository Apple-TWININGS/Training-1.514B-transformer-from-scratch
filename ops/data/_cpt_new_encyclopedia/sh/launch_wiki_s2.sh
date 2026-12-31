#!/bin/bash
B=/root/autodl-tmp/corpus-knowledge-cpt/_enc_build
D=/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/encyclopedia/zhwiki
rm -f $D/*.bin $D/*.part $D/_zhwiki_stats.json $B/wiki_s2_qa_kept.json
cd $B || exit 1
setsid nohup /root/miniconda3/bin/python -u wiki_stage2.py > $B/logs/wiki_s2.log 2>&1 < /dev/null &
echo "wiki_stage2 relaunched pid $!"
sleep 15
tail -3 $B/logs/wiki_s2.log
