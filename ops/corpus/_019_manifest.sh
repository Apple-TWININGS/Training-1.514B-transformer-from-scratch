#!/bin/bash
# 生成 019 上可清空目录的清单：文件名+大小（用于和 002 对账，只读）
set -u
for d in arms pretrain500 corpus-md corpus-add-1026 v19_add code-v20; do
  p=/root/autodl-tmp/$d
  [ -d "$p" ] || { echo "## $d MISSING"; continue; }
  echo "## $d $(du -sh $p 2>/dev/null | cut -f1)"
  find "$p" -maxdepth 2 -type f -printf '%10s %P\n' 2>/dev/null | sort -k2 | head -60
done
echo '## sft-qa5 count'
ls -1 /root/autodl-tmp/sft-qa5-*.json 2>/dev/null | wc -l
echo '## raw019'
du -sh /root/autodl-tmp/raw019/* 2>/dev/null
