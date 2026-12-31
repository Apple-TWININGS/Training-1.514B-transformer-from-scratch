#!/bin/bash
DS=ffatty/plaintext-wikipedia-full-chinese
echo '=== tree'
curl -sL --max-time 40 "https://hf-mirror.com/api/datasets/$DS/tree/main?recursive=true" | /root/miniconda3/bin/python -c "
import sys,json
d=json.load(sys.stdin)
for x in d:
 print(x.get('type'), x.get('size'), x.get('path'))
" 2>&1 | head -40
echo '=== manifest.json'
curl -sL --max-time 30 "https://hf-mirror.com/datasets/$DS/raw/main/manifest.json" | head -c 2000
echo
echo '=== build-manifest.json'
curl -sL --max-time 30 "https://hf-mirror.com/datasets/$DS/raw/main/data/build-manifest.json" | head -c 3000
echo
echo '=== corpus-profile.json'
curl -sL --max-time 30 "https://hf-mirror.com/datasets/$DS/raw/main/corpus-profile.json" | head -c 1500
echo
echo '=== README rest'
curl -sL --max-time 30 "https://hf-mirror.com/datasets/$DS/raw/main/README.md" | sed -n '30,120p'
