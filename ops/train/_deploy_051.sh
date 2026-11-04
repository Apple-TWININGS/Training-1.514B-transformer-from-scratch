#!/bin/bash
# 051：解包代码 + 落 tokenizer/config + 环境自检（为 1 卡 smoke 做准备）
set -u
cd /root
if [ -f /root/repo_slim.tgz ]; then
  rm -rf /root/repo && mkdir -p /root/repo
  tar -xzf /root/repo_slim.tgz -C /root/repo
  echo "解包完成：$(find /root/repo -type f | wc -l) 个文件"
else
  echo '缺 /root/repo_slim.tgz'
fi
echo '== 关键文件 =='
for f in config-1_5b.yaml researcher/pretrain500.py ops/train/_shard_stream.py; do
  if [ -e "/root/repo/$f" ]; then echo "  有 $f"; else echo "  缺 $f"; fi
done
echo '== tokenizer =='
ls -l /root/autodl-tmp/tokenizer65k/tokenizer.json 2>/dev/null || echo '  (还没传)'
echo '== 环境 =='
/root/miniconda3/bin/python -c "import torch, sys; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>&1 | tail -2
/root/miniconda3/bin/python -c "import tokenizers, numpy; print('tokenizers', tokenizers.__version__, 'numpy', numpy.__version__)" 2>&1 | tail -1
echo '== 盘 =='
df -BG /root/autodl-tmp | tail -1
