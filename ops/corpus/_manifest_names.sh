#!/bin/bash
# 只输出文件名（相对路径），用于 019/002 是否互为子集的比对
set -u
for d in arms pretrain500 corpus-add-1026 v19_add corpus-md _archived_evidence _up data; do
  p=/root/autodl-tmp/$d
  [ -d "$p" ] || continue
  ( cd "$p" 2>/dev/null && find . -type f | sed "s|^\./|$d/|" )
done
