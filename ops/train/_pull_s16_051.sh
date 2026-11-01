#!/bin/bash
# 051：从 002 拉 M500L_S16（真正训练到 S16 的那份，2.04GB），然后用它做 S16-gap 臂
set -u
export SSHPASS='__PASS__'
H=connect.nma1.seetacloud.com
P=20639
U=root
DST=/root/autodl-tmp/ckpt_base/M500L_S16.pt
echo '== 002 上有哪些 M500L_S* =='
sshpass -e ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p "$P" "$U@$H" \
  "ls -l /root/autodl-tmp/pretrain500/ 2>/dev/null | head -8; ls -l /root/autodl-tmp/pretrain500_019/ 2>/dev/null | head -8" || true
echo '== 尝试拉 S16 =='
for cand in /root/autodl-tmp/pretrain500/M500L_S16.pt /root/autodl-tmp/pretrain500_019/M500L_S16.pt; do
  if sshpass -e ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p "$P" "$U@$H" "[ -f $cand ] && echo YES" 2>/dev/null | grep -q YES; then
    echo "found $cand"
    sshpass -e scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -P "$P" "$U@$H:$cand" "$DST" 2>&1 | tail -2
    break
  fi
done
ls -l "$DST" 2>/dev/null || echo '没拉到 S16（可能不在 002 上，需要用户上传）'
