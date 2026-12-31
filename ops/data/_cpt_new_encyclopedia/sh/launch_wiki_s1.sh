#!/bin/bash
B=/root/autodl-tmp/corpus-knowledge-cpt/_enc_build
rm -f $B/wiki_s1/*
ls -la $B/wiki_s1/ | head -4
cd $B || exit 1
setsid nohup /root/miniconda3/bin/python -u wiki_stage1.py > $B/logs/wiki_s1.log 2>&1 < /dev/null &
echo "wiki_stage1 launched pid $!"
sleep 20
tail -3 $B/logs/wiki_s1.log
echo '--- edu'
tail -2 $B/logs/zh_edu_clean.log
