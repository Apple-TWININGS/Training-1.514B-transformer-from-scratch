#!/bin/bash
# 002：建 v21 目录（含 stem_text / books_zh）
set -u
mkdir -p ${CKPT_DIR}/corpus-v21/{guten_books,guten_phil,stem_text,books_zh}
ls -d ${CKPT_DIR}/corpus-v21/*/
df -BG ${CKPT_DIR} | tail -1
