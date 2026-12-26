#!/bin/bash
# 002：建 v21 目录
set -u
mkdir -p ${CKPT_DIR}/corpus-v21/guten_books ${CKPT_DIR}/corpus-v21/guten_phil
ls -ld ${CKPT_DIR}/corpus-v21/*
df -BG ${CKPT_DIR} | tail -1
