#!/bin/bash
# 把 051 系统盘 /root 下的项目目录搬到 010，核对一致后再删本地副本。
# 布局：xlarchive 13G -> 010:/root/xlarchive（系统盘 20G 空）
#       det_check/farr/sa_hgnn/tf-logs -> 010:/root/autodl-tmp/from-051/rootproj/（数据盘 10G 空）
set -u
export SSHPASS='9DiP7xBF7jVv'
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com "$@"; }

echo "==== 搬前 ===="
df -h / | tail -1
R 'df -h / /root/autodl-tmp | tail -2'

echo "==== 目标目录 ===="
R 'mkdir -p /root/xlarchive /root/autodl-tmp/from-051/rootproj'

echo "==== rsync xlarchive (13G) ===="
sshpass -e rsync -a --rsh="ssh -p 56236 -o StrictHostKeyChecking=no" \
    /root/xlarchive/ root@connect.nma1.seetacloud.com:/root/xlarchive/ 2>&1 | tail -3

echo "==== rsync 项目目录 ===="
for d in det_check farr sa_hgnn tf-logs; do
  [ -e "/root/$d" ] || { echo "  跳过 $d（不存在）"; continue; }
  echo "  -> $d"
  sshpass -e rsync -a --rsh="ssh -p 56236 -o StrictHostKeyChecking=no" "/root/$d/" \
      "root@connect.nma1.seetacloud.com:/root/autodl-tmp/from-051/rootproj/$d/" 2>&1 | tail -2
done

echo "==== 核对：文件数 + 字节 ===="
ok=1
chk() {  # chk <本地路径> <远端路径> <名字>
  local loc="$1" rem="$2" name="$3"
  local ln rn lb rb
  ln=$(find "$loc" -type f | wc -l)
  rn=$(R "find $rem -type f | wc -l")
  lb=$(find "$loc" -type f -printf '%s\n' | awk '{s+=$1} END{print s}')
  rb=$(R "find $rem -type f -printf '%s\\n' | awk '{s+=\$1} END{print s}'")
  printf '  %-12s 本地 %5s 文件 %12s B ｜ 远端 %5s 文件 %12s B\n' "$name" "$ln" "$lb" "$rn" "$rb"
  [ "$ln" = "$rn" ] && [ "$lb" = "$rb" ] || { echo "    !! $name 不一致，停止"; ok=0; }
}
chk /root/xlarchive /root/xlarchive xlarchive
for d in det_check farr sa_hgnn tf-logs; do
  [ -e "/root/$d" ] && chk "/root/$d" "/root/autodl-tmp/from-051/rootproj/$d" "$d"
done

echo "==== 搬后 ===="
df -h / | tail -1
R 'df -h / /root/autodl-tmp | tail -2'

if [ "$ok" = "1" ]; then
  echo "==== 核对全等，删 051 本地副本 ===="
  for d in xlarchive det_check farr sa_hgnn tf-logs; do
    [ -e "/root/$d" ] && rm -rf "/root/$d" && echo "  已删 /root/$d"
  done
  echo "==== 最终 ===="
  df -h / | tail -1
  du -sh /root/*/ 2>/dev/null | sort -hr | head
else
  echo "==== 有文件不一致，保留本地不删 ===="
fi
