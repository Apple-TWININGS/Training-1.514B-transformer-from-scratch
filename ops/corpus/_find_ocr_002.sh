#!/bin/bash
# 002：找 OCR 文本落在哪、有多少
set -u
echo '== 找 _txt_ocr / ocr 目录 =='
find /root /root/autodl-tmp -maxdepth 4 -type d \( -name '_txt_ocr' -o -name '*ocr*' \) 2>/dev/null | head -10
echo '== md_book profile 规模 =='
du -sh /root/autodl-tmp/corpus-v20/md_book 2>/dev/null
ls /root/autodl-tmp/corpus-v20/md_book/*.bin 2>/dev/null | wc -l
echo '== 有没有 ocr 相关 profile =='
/root/miniconda3/bin/python - <<'EOF'
import json
m = json.load(open('/root/autodl-tmp/corpus-v20/manifest.json', encoding='utf-8'))
for name, info in sorted(m['profiles'].items()):
    if any(k in name for k in ('book', 'ocr', 'pdf', 'md_')):
        print(f"  {name:<14}{info.get('train_tokens',0):>14,}  origin={info.get('origin')}")
EOF
