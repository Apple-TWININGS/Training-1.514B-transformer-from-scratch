echo '===== _cmmlu_full_v16.py ====='
cat /root/autodl-tmp/pilot/_cmmlu_full_v16.py
echo
echo '===== _cmmlu_full_v14.py ====='
cat /root/autodl-tmp/pilot/_cmmlu_full_v14.py
echo
echo '===== _timing_cmmlu.py ====='
cat /root/autodl-tmp/pilot/_timing_cmmlu.py
echo
echo '===== v16 files ====='
ls -la /root/autodl-tmp/pilot/ | grep -Ei 'v16|cmmlu_full'
echo
echo '===== v16 jsonl stats ====='
for f in /root/autodl-tmp/pilot/*v16*cmmlu*.jsonl; do echo "$f"; wc -l "$f"; tail -2 "$f"; done
echo
echo '===== mcq dir ====='
ls -la /root/autodl-tmp/mcq | head -20
find /root/autodl-tmp/mcq -maxdepth 2 -type d | head -20
