#!/bin/bash
# 051：直接从 002 拉 500M 基座（云间比家用上行快得多）
# 密码由调用方替换 __PASS__，不要把它贴到任何日志里。
set -u
export SSHPASS='__PASS__'
DST=/root/autodl-tmp/ckpt_base
mkdir -p "$DST"
H=connect.nma1.seetacloud.com
P=20639
U=root

echo "== 002 上有哪些 500M 权重 =="
sshpass -e ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p $P $U@$H \
  "find /root/autodl-tmp/pretrain500_019 -maxdepth 2 -name '*.pt' -printf '%10s %p\n' 2>/dev/null | sort -n | tail -12" || echo '  列出失败'

for f in n1/M500L_N1_s1000.pt; do
  name=$(basename "$f")
  echo "== 拉 $f → $DST/$name =="
  timeout 1800 sshpass -e scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -P $P "$U@$H:/root/autodl-tmp/pretrain500_019/$f" "$DST/$name" 2>&1 | tail -2
  ls -l "$DST/$name" 2>/dev/null
done
