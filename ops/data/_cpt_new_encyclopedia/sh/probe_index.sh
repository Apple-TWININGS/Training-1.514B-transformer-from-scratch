#!/bin/bash
C=/root/autodl-tmp/corpus-knowledge-cpt
echo '=== cpt_new dirs'; ls -la $C/cpt_new/
echo '=== cwt'; ls -la $C/cpt_new/cwt/ | head -20
echo '=== english'; ls -la $C/cpt_new/english/ | head -20
echo '=== cwt manifest head'; head -c 1800 $C/cpt_new/cwt/manifest.json 2>/dev/null; echo
echo '=== search old hash indexes'
ls -la /root/autodl-tmp/_unseen_audit/ 2>/dev/null | head -30
find /root/autodl-tmp /root -maxdepth 3 -type f \( -iname '*hash*idx*' -o -iname '*hash*index*' -o -iname '*fullhash*' -o -iname '*doc_hashes*' -o -iname '*hashset*' \) -printf '%s %p\n' 2>/dev/null | sort -nr | head -30
echo '=== _unseen_audit hash_compare keys'
/root/miniconda3/bin/python - <<'EOF'
import json,os
p='/root/autodl-tmp/_unseen_audit/hash_compare.json'
if os.path.exists(p):
    d=json.load(open(p))
    print(type(d), list(d.keys())[:20] if isinstance(d,dict) else len(d))
    s=json.dumps(d)[:1000]; print(s)
EOF
echo '=== other audit dirs'
ls -d /root/autodl-tmp/_*audit* /root/autodl-tmp/*hash* /root/autodl-tmp/*index* 2>/dev/null | head -20
