#!/bin/bash
# 002：建 v21 目录（含 stem_text / books_zh）
set -u
mkdir -p /root/autodl-tmp/corpus-v21/{guten_books,guten_phil,stem_text,books_zh}
ls -d /root/autodl-tmp/corpus-v21/*/
df -BG /root/autodl-tmp | tail -1
