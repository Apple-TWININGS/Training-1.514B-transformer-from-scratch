#!/bin/bash
# 002：建 v21 目录
set -u
mkdir -p /root/autodl-tmp/corpus-v21/guten_books /root/autodl-tmp/corpus-v21/guten_phil
ls -ld /root/autodl-tmp/corpus-v21/*
df -BG /root/autodl-tmp | tail -1
