#!/bin/bash
# 019 → 010 直连搬迁（33 MB/s 实测）：只搬 019 独有的东西（pretrain500 独有 e/o M500L.latest.pt 等 + _archived_evidence）
set -u
H=connect.nma1.seetacloud.com
P=56236
export SSHPASS='9DiP7xBF7jVv'
DEST=/root/autodl-tmp/from-019
sshpass -e ssh -p $P -o StrictHostKeyChecking=no root@$H "mkdir -p $DEST" || exit 1
for d in pretrain500 _archived_evidence; do
  echo "=== $d ($(du -sh /root/autodl-tmp/$d 2>/dev/null | cut -f1)) ==="
  t0=$(date +%s)
  sshpass -e rsync -a --partial --no-compress -e "ssh -p $P -o StrictHostKeyChecking=no" \
    /root/autodl-tmp/$d root@$H:$DEST/ 2>&1 | tail -3
  echo "  耗时 $(( $(date +%s) - t0 ))s"
done
echo '=== 目标端核对 ==='
sshpass -e ssh -p $P -o StrictHostKeyChecking=no root@$H "du -sh $DEST/*; find $DEST -type f | wc -l" 2>&1 | tail -6
echo '=== 源端 ==='
du -sh /root/autodl-tmp/pretrain500 /root/autodl-tmp/_archived_evidence 2>/dev/null
find /root/autodl-tmp/pretrain500 /root/autodl-tmp/_archived_evidence -type f | wc -l
