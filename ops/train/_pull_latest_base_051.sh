#!/bin/bash
# 051：从 002 拉「从没做过 SFT」的基座 M500L.latest.pt（1.02 GB，fp16，无 meta）
set -u
export SSHPASS='__PASS__'
H=connect.nma1.seetacloud.com
P=20639
U=root
DST=/root/autodl-tmp/ckpt_base/M500L_base.pt
mkdir -p /root/autodl-tmp/ckpt_base
echo '== 拉 M500L.latest.pt =='
sshpass -e scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -P "$P" "$U@$H:/root/autodl-tmp/pretrain500_019/M500L.latest.pt" "$DST" 2>&1 | tail -2
ls -l "$DST" 2>/dev/null
/root/miniconda3/bin/python - <<'EOF'
import torch
p = '/root/autodl-tmp/ckpt_base/M500L_base.pt'
sd = torch.load(p, map_location='cpu', weights_only=False, mmap=True)
print('键:', list(sd)[:5])
m = sd.get('model') or {}
print('dtype', next(iter(m.values())).dtype if m else '?', '| meta', sd.get('meta'))
print('参数量 {:,}'.format(sum(v.numel() for v in m.values()) + sum(v.numel() for v in (sd.get('head') or {}).values())))
EOF
