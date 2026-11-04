#!/bin/bash
#: 把 v20 的 manifest 拉到 019（语料本体仍在 002，流式取）
set -u
D=/root/autodl-tmp/corpus-v20
mkdir -p "$D"
if [ -s "$D/manifest.json" ]; then
  echo "  manifest 已存在: $(stat -c %s "$D/manifest.json") 字节"
else
  rsync -a -e "ssh -p 20639 -i /root/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes" \
    root@connect.nma1.seetacloud.com:$D/manifest.json "$D/" && \
  echo "  已拉到: $(stat -c %s "$D/manifest.json") 字节"
fi
#: 顺带确认 profile 数
/root/miniconda3-py311/bin/python - <<'PY'
import json
m = json.load(open("/root/autodl-tmp/corpus-v20/manifest.json"))
print(f"  profile {len(m['profiles'])} · token {m['total_train_tokens']:,} · 版本 {m['corpus_version']}")
PY
