#!/bin/bash
# 输出指定目录下所有文件的「大小 相对路径」，用于两台机器对账（只读）
set -u
for d in arms pretrain500 corpus-add-1026 v19_add corpus-md _archived_evidence _up data; do
  p=/root/autodl-tmp/$d
  [ -d "$p" ] || continue
  find "$p" -type f -printf '%s %P\n' 2>/dev/null | sed "s|^|$d/|"
done
