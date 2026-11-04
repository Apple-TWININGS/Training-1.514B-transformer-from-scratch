#!/bin/bash
# 002：guten_books 已到字节数（和本地目标对比）
set -u
ls -l /root/autodl-tmp/corpus-v21/guten_books/ 2>/dev/null | tail -n +2 | awk '{printf "  %-26s %12d\n", $9, $5}'
du -sh /root/autodl-tmp/corpus-v21/guten_books 2>/dev/null
df -BG /root/autodl-tmp | tail -1
