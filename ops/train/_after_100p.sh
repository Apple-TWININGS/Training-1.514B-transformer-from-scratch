#!/bin/bash
# 002：等预训练到 100% → 落 base100p.pt → 校验 → scp 到 051 → 开 SFT 矩阵（2026-11-26）
set -u
PY=/root/miniconda3/bin/python
SRC=/root/autodl-tmp/ckpt_31b_v2/latest.pt
DST=/root/autodl-tmp/ckpt_100p/base100p.pt
LOG=/root/_after_100p.log
exec >> "$LOG" 2>&1
echo "== [$(date '+%F %T')] 等待预训练进程退出"
while pgrep -f "_train_1b_v2.py" > /dev/null; do sleep 30; done
echo "== [$(date '+%F %T')] 训练进程已退出"

mkdir -p /root/autodl-tmp/ckpt_100p
cp "$SRC" "$DST"
ls -lh "$DST"

$PY - <<'PY'
import torch
ck = torch.load('/root/autodl-tmp/ckpt_100p/base100p.pt', map_location='cpu', weights_only=False, mmap=True)
meta = ck.get('meta') or {}
arch = ck.get('arch') or {}
n = sum(v.numel() for v in ck['model'].values() if hasattr(v, 'numel'))
print('params', f'{n/1e9:.3f}B', '| layers', arch.get('n_layer'), '| vocab', ck.get('vocab'),
      '| meta.step', meta.get('step'), '| meta.tokens', meta.get('tokens'))
PY

echo "== [$(date '+%F %T')] 推送到 051"
printf '#!/bin/bash\necho "IK//UCWl9A3/"\n' > /root/_ask051.sh
chmod +x /root/_ask051.sh
SSH_ASKPASS=/root/_ask051.sh SSH_ASKPASS_REQUIRE=force setsid -w \
  scp -P 15553 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  "$DST" root@36.137.238.251:/root/autodl-tmp/ckpt_100p/base100p.pt
echo "== [$(date '+%F %T')] scp rc=$?"

echo "== [$(date '+%F %T')] 启动 SFT 矩阵（4 波 × 2 臂）"
bash /root/repo/ops/sft/_run_matrix_20261126.sh "$DST"
echo "== [$(date '+%F %T')] SFT 矩阵结束"
touch /root/_sft_matrix.done
